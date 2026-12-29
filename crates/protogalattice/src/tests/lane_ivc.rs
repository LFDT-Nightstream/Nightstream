//! v1's IVC in one slot (DR-030; `Spec/IVC/Scheme/V1.lean`), on Lean's `F'` on the lane cube,
//! `vectors/lane_package/`. The package is Lean's: `F'` alone against its metadata, and
//! with the reference block attached, the interface, v1's layout, the assembly's words, its block
//! cells cell for cell against Lean's region, and `pp`. The base case is Lean's from the seed and
//! `z0` alone: `u_⊥`'s digest, `h_in`, `x` and the base step's assembled assignment, word for word.
//! The cap of `L` steps, the final proof's rejections, the setup checks, an application that ignores
//! a state value and the run's own witness run on a circuit of one row on `2^11` columns and `2^11`
//! ring elements under κ = 2, a fixture of another profile, where a fold takes milliseconds; the
//! runs at v1 are ignored here and run in release
//! (`cargo test --release -p protogalattice --lib ivc_ -- --ignored`).

use std::sync::OnceLock;
use std::time::Instant;
use std::vec;
use std::vec::Vec;

use pgl_arith::{D, Fq, Q, codec};
use pgl_testvec::{golden_words, lane_package_meta, package_file};

use super::package::{circuit_is_leans, hex, lean, words};
use super::row_ccs;
use crate::circuit::fprime::assembly::{AssemblyError, LaneAssembly, slot_head};
use crate::backend::{Cpu, Reason, Secret};
use crate::circuit::builder::{Affine, ExecuteError, Row, StepBuilder, StepCircuit};
use crate::folding::transcript::bundle::Reject;
use crate::ccs::{Ccs, Cell, row};
use crate::circuit::apps::{chain, counter, inverse};
use crate::folding::{LaneAccInstance, LaneAccumulator, LaneSetup, Layout, Span};
use crate::prover::LaneRunState;
use crate::lifecycle::{IvcError, IvcReject, LaneFinalProof, LaneIvc, LaneIvcKey, slot_width, state_hash, verify_lane_ivc};
use crate::circuit::fprime::package::Package;
use crate::folding::commitment::{KeySpec, PpDigest};
use crate::ccs::shape::Profile;

/// The tests' profile on small circuits: v1's with κ = 2.
pub(super) const TINY: Profile = Profile::V1.with_kappa(2);

fn fq(v: u64) -> Fq {
    Fq::from_canonical(v).expect("canonical")
}

pub(super) fn get(xs: &[Fq]) -> Vec<u64> {
    xs.iter().map(|x| x.get()).collect()
}

/// The reference application's next state, from its own `execute`.
pub(super) fn chain_step(z: &[Fq]) -> Vec<Fq> {
    chain::circuit().execute(z, &[]).expect("the chain's step").declassify(Reason::Export)[5..9].to_vec()
}

/// The word at byte `at` plus one, modulo `q`.
pub(super) fn word_plus_one(bytes: &mut [u8], at: usize) {
    let w = u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"));
    bytes[at..at + 8].copy_from_slice(&((w + 1) % Q).to_le_bytes());
}

/// The word at byte `at` set to `q`, which no canonical word is.
pub(super) fn set_q(bytes: &mut [u8], at: usize) {
    bytes[at..at + 8].copy_from_slice(&Q.to_le_bytes());
}

/// `z_{i+1} = (z_0 + 1, z_1 + 1, z_2 + 1, z_0)`, with an assertion `z_3 + 1 = z_3 + 1` whose read
/// of `z_3` cancels, so no cell reads `z_3`.
pub(super) fn ignores_z3() -> StepCircuit {
    let mut b = StepBuilder::new(Row, 4, 0);
    let z = b.input_state();
    b.assert_eq(z[3] + Fq::ONE, z[3] + Fq::ONE);
    b.finish(&[z[0] + Fq::ONE, z[1] + Fq::ONE, z[2] + Fq::ONE, z[0].into()]).expect("a well-formed step")
}

/// A list of words in the lane package's golden base step.
fn golden(key: &str) -> Vec<Fq> {
    golden_words(&lane_package_meta(), key).into_iter().map(fq).collect()
}

fn seed() -> [u8; 32] {
    hex(lane_package_meta()["golden"]["seed"].as_str().expect("seed")).try_into().expect("32 bytes")
}

/// Lean's `F'` on the lane cube at v1, loaded once.
pub(super) fn lane_v1() -> &'static Package {
    static PACKAGE: OnceLock<Package> = OnceLock::new();
    PACKAGE.get_or_init(|| lean(pgl_testvec::circuit_files(&lane_package_meta())))
}

/// The reference block attached to it, once.
fn v1_assembly() -> &'static LaneAssembly {
    static ASSEMBLY: OnceLock<LaneAssembly> = OnceLock::new();
    ASSEMBLY.get_or_init(|| super::on_fields(lane_v1().clone(), chain::circuit()).expect("the reference block fits"))
}

/// Lean's compact `F'` (`vectors/lane_package_v2/`).
pub(super) fn compact_fprime() -> Package {
    let meta = pgl_testvec::load_json("lane_package_v2/fprime_v2.json");
    let (ccs, witness, inputs) = pgl_testvec::circuit_files(&meta);
    Package::from_protocol_bytes(crate::LaneProtocol::CompactV2, &ccs, &witness, inputs).unwrap()
}

pub(super) fn compact_chain_assembly() -> LaneAssembly {
    super::on_fields(compact_fprime(), chain::circuit()).unwrap()
}

/// The setup of `assembly` on its layout under its profile, with the key of `seed`.
fn setup_of(assembly: &LaneAssembly, seed: [u8; 32]) -> LaneSetup {
    LaneSetup::new(assembly.to_ccs(), assembly.layout().clone(), assembly.profile(), KeySpec::Seed(seed)).expect("the assembly's setup")
}

/// The golden assembly's setup, from the public constructor: one pass over its CCS's words, for
/// `pp`.
fn v1_setup() -> &'static LaneSetup {
    static SETUP: OnceLock<LaneSetup> = OnceLock::new();
    SETUP.get_or_init(|| setup_of(v1_assembly(), seed()))
}

/// The golden assembly's key, from one copy of it.
fn v1_key() -> &'static LaneIvcKey {
    static KEY: OnceLock<LaneIvcKey> = OnceLock::new();
    KEY.get_or_init(|| LaneIvcKey::new(v1_assembly().clone(), seed()))
}

/// `F'` alone against its metadata: its sizes, `2^25` rows and `2^17` columns, the CCS read back to
/// its file, the witness program's columns of the golden base step word for word, every row
/// holding, and its profile v1's, κ = 17. The reference block that `circuits::chain` builds is
/// `app.bin` cell for cell.
#[test]
fn ivc_lane_package_is_leans() {
    let meta = lane_package_meta();
    circuit_is_leans(&meta, lane_v1());
    assert_eq!(lane_v1().profile(), Profile::V1, "Lean's package is v1's");
    assert_eq!(u64::from(Profile::V1.kappa), meta["kappa"].as_u64().expect("kappa"), "κ");
    let block = chain::circuit();
    assert_eq!(block.ccs().to_bytes(), package_file(&meta, "reference"), "Rust's reference block is app.bin, cell for cell");
    let num = |k: &str| meta["reference"][k].as_u64().unwrap_or_else(|| panic!("no `reference.{k}`")) as usize;
    assert_eq!((block.rows(), block.columns() - 9, block.ccs().assignment_len()), (num("used_rows"), num("own_columns"), num("size")));
}

/// The package with the reference block attached and the base case (`transition_base`) from the
/// seed and `z0` alone. The interface and v1's layout are the metadata's, the assembly's words,
/// used rows and columns are its golden assembly's, its block cells are Lean's region cell for
/// cell, and `pp` is the metadata's, through the setup and through `PpDigest::derive_lane`. The
/// key is `pp`'s words. `u_⊥`'s digest, `h_in = stateHash(key, 0, z0, z0, u_⊥)` and
/// `x = stateHash(key, 1, z0, z1, u_⊥)` are Lean's, and the base step gives Lean's assembled
/// assignment word for word.
#[test]
fn ivc_lane_base_case_is_leans() {
    let meta = lane_package_meta();
    let num = |obj: &str, k: &str| meta[obj][k].as_u64().unwrap_or_else(|| panic!("no `{obj}.{k}`")) as usize;
    let at = v1_assembly().interface();
    let derived = [at.state_width, at.zi_column, at.z_next_column(), at.first_row, at.first_column];
    let named = ["state_width", "zi_column", "z_next_column", "first_row", "first_column"].map(|k| num("interface", k));
    assert_eq!(derived, named, "the interface derived from the package is the metadata's");
    assert_eq!(at.zi_column, 1 + 8 + slot_head(4) + 4, "z_i after 1, the public states and the slot's head");

    // v1's reference layout: column c > 0 before the block's end on lanes 41 (c − 1) to 41 c − 1,
    // lane l coefficient l mod 64 of element l / 64, the block's own columns on `field` spans, and
    // no lane after them.
    let layout = v1_assembly().layout();
    let (m, columns, digits, head) = (meta["ring_elements"].as_u64().expect("ring_elements") as usize, meta["columns"].as_u64().expect("columns") as usize, num("lanes", "digits"), num("lanes", "head"));
    let own = v1_assembly().block().fields();
    assert_eq!((layout.m(), layout.columns(), layout.width(0), layout.width(1), head), (m, columns, 0, digits, at.first_column), "v1's layout's sizes and head");
    assert_eq!(layout.spans(), Some((head, &spans_of(&meta["lanes"]["spans"])[..])), "the metadata's spans");
    assert_eq!(layout.spans(), Some((head, &own[..])), "a field value an own column");
    assert_eq!((num("lanes", "elements"), num("lanes", "words")), ((digits * (head - 1 + own.len())).div_ceil(D), 1 + own.len()), "its elements and its words in pp");
    let rule: Vec<Vec<(u32, u32)>> = (0..columns as u32)
        .map(|c| if c == 0 || c as usize >= head + own.len() { Vec::new() } else { (0..digits as u32).map(|i| digits as u32 * (c - 1) + i).map(|l| (l / D as u32, l % D as u32)).collect() })
        .collect();
    assert_eq!(lanes(layout), lanes(&Layout::new(m, &rule).expect("the rule's spans")), "the metadata's rule, span for span");
    // Every element the assignment reaches is read by its two or three pieces, of at most 104
    // patterns: a field value's first piece from each of 64 coefficients and its second for each of
    // the 40 starts that leave one.
    let owners = v1_setup().owners();
    assert!((0..v1_setup().live_elements()).all(|k| (1..=3).contains(&owners.pieces(k).len())), "every element by its pieces");
    assert!(owners.patterns().len() <= 104, "{} patterns", owners.patterns().len());

    let ccs = v1_assembly().to_ccs();
    let s = ccs.summary();
    assert_eq!((1usize << s.log_rows(), 1usize << s.log_cols()), (num_top(&meta, "rows"), columns), "the assembly's rows and columns, the package's");
    assert_eq!(ccs.word_count(), num("golden", "ccs_words"), "ccsWords of the assembly");
    let used = |l: usize| ccs.matrices()[l].iter().map(|c| (c.row + 1, c.col + 1)).fold((0, 0), |(r, c), (r2, c2)| (r.max(r2), c.max(c2)));
    let (rows, cols) = (0..ccs.matrices().len()).map(used).fold((0, 0), |(r, c), (r2, c2)| (r.max(r2), c.max(c2)));
    assert_eq!((rows as usize, cols as usize, ccs.assignment_len()), (num("golden", "rows"), num("golden", "columns"), num("golden", "columns")), "the assembly's used rows and columns");
    let read = Ccs::from_bytes(&ccs.to_bytes()).expect("the assembly's words read back");
    assert_eq!((read.summary(), read.matrices()), (ccs.summary(), ccs.matrices()), "the assembly reads back from its words, rows and columns apart");

    // Lean's region: for each matrix, its cell count from the block's first row on, then each
    // cell's row, column and value.
    let region = words(&package_file(&meta, "region"));
    let mut at_word = 0;
    for (l, cells) in ccs.matrices().iter().enumerate() {
        let n = region[at_word] as usize;
        let lean: Vec<Cell> = region[at_word + 1..at_word + 1 + 3 * n].chunks(3).map(|c| Cell { row: c[0] as u32, col: c[1] as u32, val: fq(c[2]) }).collect();
        at_word += 1 + 3 * n;
        let ours: Vec<Cell> = cells.iter().filter(|c| c.row as usize >= at.first_row).copied().collect();
        assert_eq!(ours, lean, "matrix {l}'s block cells, cell for cell");
    }
    assert_eq!(at_word, region.len(), "the region holds the four matrices and no more");

    let key = v1_setup().verifier_key();
    let pp = key.pp();
    assert_eq!(pp.words().iter().flat_map(|w| w.get().to_le_bytes()).collect::<Vec<_>>(), hex(meta["golden"]["pp"].as_str().expect("pp")), "pp is the metadata's");
    assert_eq!(PpDigest::derive_lane(&ccs, layout, &Profile::V1, &seed()), Ok(pp), "pp from the CCS, the layout and the seed alone");
    assert_eq!(&pp.words()[..], &golden("key")[..], "the key is pp's words");
    assert_eq!(v1_key().lane_key(), key, "the verifier's key is the prover's");
    let shape = key.shape();
    assert_eq!((shape.kappa(), shape.m(), shape.ellz(), shape.ell()), (17, 1 << 19, 17, 25), "v1's shape");
    assert_eq!(v1_setup().live_elements(), (41 * (num("golden", "columns") - 1)).div_ceil(D), "an assignment reaches the elements of its columns' 41 lanes each");

    let start = LaneAccumulator::initial(key);
    let u0: Vec<u64> = meta["golden"]["u0"]["digest"].as_array().expect("u0.digest").iter().map(|w| w.as_str().expect("a decimal").parse().expect("a word")).collect();
    assert_eq!(get(start.digest()), u0, "u_⊥'s digest");
    let (z0, z1) = (golden("z0"), golden("z1"));
    assert_eq!(z1, chain_step(&z0), "z_1 is the chain's step on z_0");
    assert_eq!(state_hash(key, 0, &z0, &z0, start.digest()), golden("h_in"), "h_in is Lean's stateHash");
    assert_eq!(v1_key().state_hash(1, &z0, &z1, &start), golden("x"), "x is Lean's stateHash");

    let cpu = Cpu::default();
    let mut ivc = LaneIvc::start(v1_assembly(), v1_setup(), &cpu, &z0).expect("starts");
    let extra = ivc.step(&[Secret::new(Fq::ONE)]);
    assert_eq!(extra, Err(IvcError::Execute(ExecuteError::PrivateInputsLength { expected: 0, found: 1 })), "the chain takes no private input");
    assert_eq!((ivc.steps(), ivc.state()), (0, &z0[..]), "and the run is as it was");
    ivc.step(&[]).expect("the base step");
    assert_eq!((ivc.steps(), ivc.state()), (1, &z1[..]), "z_1 is the chain's step on z_0");
    let w = ivc.last_assignment().expect("one assignment").declassify(Reason::Export);
    assert_eq!(get(&w), words(&package_file(&meta, "assignment")), "Lean's golden assembled assignment");
    let short = LaneIvc::start(v1_assembly(), v1_setup(), &cpu, &z0[1..]);
    assert!(matches!(short, Err(IvcError::StateWidth { expected: 4, found: 3 })));
}

fn num_top(meta: &pgl_testvec::Value, k: &str) -> usize {
    meta[k].as_u64().unwrap_or_else(|| panic!("no `{k}`")) as usize
}

/// The metadata's span runs, each its span, first own column and length, as spans.
fn spans_of(runs: &pgl_testvec::Value) -> Vec<Span> {
    let mut spans = Vec::new();
    for run in runs.as_array().expect("span runs") {
        let span = match run["span"].as_str() {
            Some("lane") => Span::Lane,
            Some("field") => Span::Field,
            other => panic!("a span is `lane` or `field`, not {other:?}"),
        };
        assert_eq!(run["start"].as_u64(), Some(spans.len() as u64), "the runs follow each other");
        spans.extend(core::iter::repeat_n(span, run["len"].as_u64().expect("len") as usize));
    }
    spans
}

/// A layout's lanes, column by column.
fn lanes(layout: &Layout) -> Vec<Vec<(usize, usize)>> {
    (0..layout.columns()).map(|c| layout.span(c).collect()).collect()
}

/// Lean's mixed layout of the reference block (`mixedSpans`): own column `j` on a `field` span when
/// 10 divides it and on a `lane` span otherwise. Rust's assembly on those spans lays every own
/// column on Lean's first lane and width (`spanPlace`), lane `l` coefficient `l mod 64` of element
/// `l / 64`, the elements and the words in pp are the metadata's, `F'`'s columns keep their lanes,
/// the columns past the block hold no lane, and `pp`, through `PpDigest::derive_lane` and through a
/// seeded setup, is the metadata's mixed `pp`.
#[test]
fn ivc_lane_mixed_layout_is_leans() {
    let meta = lane_package_meta();
    let mixed = &meta["mixed"];
    let spans = spans_of(&mixed["spans"]);
    assert!(spans.iter().enumerate().all(|(j, &s)| s == if j % 10 == 0 { Span::Field } else { Span::Lane }), "Lean's mixed spans");
    let assembly = LaneAssembly::new(lane_v1().clone(), chain::circuit(), &spans).expect("the mixed layout fits");
    let (layout, head) = (assembly.layout(), assembly.interface().first_column);
    assert_eq!((mixed["head"].as_u64(), layout.spans()), (Some(head as u64), Some((head, &spans[..]))), "its head and spans");
    let places = mixed["own_columns"].as_array().expect("own_columns");
    assert_eq!(places.len(), spans.len(), "one place an own column");
    let lane = |l: usize| (l / D, l % D);
    for (j, place) in places.iter().enumerate() {
        let p: Vec<usize> = place.as_array().expect("a place").iter().map(|v| v.as_u64().expect("a word") as usize).collect();
        let want: Vec<(usize, usize)> = (p[0]..p[0] + p[1]).map(lane).collect();
        assert_eq!(layout.span(head + j).collect::<Vec<_>>(), want, "own column {j}, cell for cell");
    }
    let elements = layout.elements_of(layout.columns());
    assert_eq!((mixed["elements"].as_u64(), mixed["words"].as_u64()), (Some(elements as u64), Some(1 + spans.len() as u64)), "its elements and words");
    assert_eq!(layout.span(head - 1).collect::<Vec<_>>(), (41 * (head - 2)..41 * (head - 1)).map(lane).collect::<Vec<_>>(), "F''s last column on its 41 lanes");
    assert_eq!((layout.width(head + spans.len()), layout.width(layout.columns() - 1)), (0, 0), "no lane past the block");
    let pp = hex(mixed["pp"].as_str().expect("pp"));
    let derived = PpDigest::derive_lane(&assembly.to_ccs(), layout, &Profile::V1, &seed()).expect("the assembly's pp");
    assert_eq!(derived.words().iter().flat_map(|w| w.get().to_le_bytes()).collect::<Vec<_>>(), pp, "pp from the CCS, the mixed layout and the seed");
    assert_ne!(derived, v1_setup().verifier_key().pp(), "the layout's words enter pp");
}

/// A circuit on the lane cube for `profile`: `2^17` rows, so `2^11` ring elements, and `2^11`
/// columns, with an input slot of `inputs` columns and one row, in which `A` reads `v` times the
/// public column 1 and the other matrices are empty, so every assignment holds it.
fn tiny_circuit(v: u64, inputs: usize, profile: Profile) -> Package {
    let mut matrices = vec![vec![Cell { row: 0, col: 1, val: Fq::reduce(v) }]];
    matrices.resize(row::MATRICES, Vec::new());
    let ccs = Ccs::unpadded(1 << 17, 1 << 11, matrices, row::terms(), 4).expect("a CCS on the lane cube").to_bytes();
    Package::from_bytes(&ccs, &[], inputs).expect("loads").with_profile(profile)
}

/// `block` attached to `tiny_circuit(v, ·, profile)` with an input slot as wide as `F'`'s on the
/// lane cube under `profile`, and the assembly's setup. The probe's slot is the smallest that holds
/// `z0`, `z_i` and `z_{i+1}`.
fn tiny_with(v: u64, block: StepCircuit, profile: Profile) -> (LaneAssembly, LaneSetup) {
    let attach = |inputs| super::on_fields(tiny_circuit(v, inputs, profile), block.clone()).expect("the block fits");
    let probe = setup_of(&attach(slot_head(4) + 3 * 4), [1; 32]);
    let assembly = attach(slot_width(probe.verifier_key(), 4));
    let setup = setup_of(&assembly, [1; 32]);
    (assembly, setup)
}

pub(super) fn tiny(block: StepCircuit) -> (LaneAssembly, LaneSetup) {
    tiny_with(1, block, TINY)
}

/// `n` honest steps of the counter on the tiny circuit from zeros: the key, `z0`, `zn` and the
/// final proof.
pub(super) fn tiny_proof(n: u32) -> (LaneIvcKey, [Fq; 4], [Fq; 4], LaneFinalProof) {
    let (assembly, setup) = tiny(counter::circuit());
    let cpu = Cpu::default();
    let z0 = [Fq::ZERO; 4];
    let mut ivc = LaneIvc::start(&assembly, &setup, &cpu, &z0).expect("starts");
    for _ in 0..n {
        ivc.step(&[]).expect("an honest step");
    }
    let proof = ivc.finish().expect("the final fold").expect("a proof");
    (LaneIvcKey::new(assembly, [1; 32]), z0, [Fq::reduce(n.into()); 4], proof)
}

/// A run takes at most `L = 64` steps: each step from the second folds the last assignment at
/// index `i − 1`, and `finish` folds the 64th at 63. The 65th step is refused before the
/// application runs, the run is as it was, and its final proof of 64 steps verifies. No step
/// gives no proof, and a run of one step verifies too.
#[test]
fn ivc_lane_run_takes_at_most_l_steps() {
    let (assembly, setup) = tiny(counter::circuit());
    let key = LaneIvcKey::new(assembly.clone(), [1; 32]);
    let cpu = Cpu::default();
    let z0 = [Fq::ZERO; 4];
    assert!(LaneIvc::start(&assembly, &setup, &cpu, &z0).expect("starts").finish().expect("nothing to fold").is_none(), "no proof of no steps");
    assert_eq!(verify_lane_ivc(&key, 0, &z0, &z0, None), Ok(()), "no steps");

    let mut ivc = LaneIvc::start(&assembly, &setup, &cpu, &z0).expect("starts");
    for i in 0..64u32 {
        ivc.step(&[]).unwrap_or_else(|e| panic!("step {i}: {e:?}"));
    }
    let z64 = [Fq::reduce(64); 4];
    assert_eq!((ivc.steps(), ivc.state()), (64, &z64[..]), "64 steps of the counter");
    assert_eq!(ivc.step(&[Secret::new(Fq::ONE)]), Err(IvcError::Full), "the 65th step, refused before the application runs");
    assert_eq!((ivc.steps(), ivc.state()), (64, &z64[..]), "and the run is as it was");
    let proof = ivc.finish().expect("the 64th fold").expect("a proof");
    assert_eq!(proof.running().index(), 63, "U_64 is at fold index 63");
    assert_eq!(proof.witness().len(), setup.live_elements(), "the witness up to the elements the assembly's columns reach");
    let bytes = proof.to_bytes();
    assert_eq!(LaneFinalProof::from_bytes(&key, 64, &bytes).as_ref(), Ok(&proof), "the bytes read back");
    assert_eq!(verify_lane_ivc(&key, 64, &z0, &z64, Some(&bytes)), Ok(()), "64 honest steps");
    assert_eq!(verify_lane_ivc(&key, 65, &z0, &z64, Some(&bytes)), Err(IvcReject::OutputHash), "64 steps' proof as 65");

    let (key, z0, z1, one) = tiny_proof(1);
    assert_eq!(one.running(), &LaneAccumulator::initial(key.lane_key()), "U_1 is u_⊥");
    assert_eq!(verify_lane_ivc(&key, 1, &z0, &z1, Some(&one.to_bytes())), Ok(()), "one honest step");
}

/// Where the parts of a final proof's bytes start: `U_n`, the input state, the bundle's output
/// state, commitment and proof, the proof's `F`, and the witness.
struct Offsets {
    acc: usize,
    input: usize,
    output: usize,
    fresh: usize,
    proof: usize,
    f: usize,
    witness: usize,
}

fn offsets(key: &LaneIvcKey) -> Offsets {
    let k = key.lane_key();
    let s = k.shape();
    let acc = 5;
    let input = acc + 8 * LaneAccInstance::word_count(s);
    let output = input + 8 * s.state_width();
    let fresh = output + 8 * s.state_width();
    let proof = fresh + codec::RQ_BYTES * s.kappa();
    let witness = proof + k.proof_len();
    let f = witness - 8 * D;
    Offsets { acc, input, output, fresh, proof, f, witness }
}

/// Every malformed final proof of an honest run of 3 steps gets its typed reason, in Lean's order
/// (`IVCReject`, which `LaneIVC.verify` returns): the API's widths and steps, the encoding, the
/// output hash, the last fold (its cap among them) and the final check.
#[test]
fn ivc_lane_every_malformed_final_proof_has_its_reason() {
    let (key, z0, zn, p) = tiny_proof(3);
    let honest = p.to_bytes();
    assert_eq!(verify_lane_ivc(&key, 3, &z0, &zn, Some(&honest)), Ok(()), "3 honest steps");
    let o = offsets(&key);
    assert_eq!(&honest[..o.acc], b"PGL\x0e\x01");
    assert_eq!(words(&honest[o.acc..o.input]), get(&p.running().instance().words()));
    assert_eq!(words(&honest[o.input..o.output]), get(p.input_state()));
    assert_eq!(words(&honest[o.output..o.fresh]), get(p.bundle().output_state()));
    assert_eq!(honest[o.fresh..o.proof], codec::encode_rq_vec(p.bundle().fresh().elements()));
    assert_eq!(&honest[o.proof..o.witness], p.bundle().proof());
    let setup = key.prover_setup();
    let live = setup.layout().elements_of(setup.assignment_len());
    assert_eq!(honest.len(), o.witness + codec::RQ_BYTES * live);
    assert_eq!(honest[o.witness..], codec::encode_rq_vec(p.witness()));
    let check = |name: &str, n: u32, edit: &dyn Fn(&mut Vec<u8>), want: IvcReject| {
        let mut bytes = honest.clone();
        edit(&mut bytes);
        assert_eq!(verify_lane_ivc(&key, n, &z0, &zn, Some(&bytes)), Err(want), "{name}");
    };
    let plus_one = |at: usize| move |b: &mut Vec<u8>| word_plus_one(b, at);
    let q_at = |at: usize| move |b: &mut Vec<u8>| set_q(b, at);

    assert_eq!(verify_lane_ivc(&key, 3, &z0[..3], &zn, Some(&honest)), Err(IvcReject::StateWidth), "two widths");
    let joined = [&z0[..], &zn[..]].concat();
    for (a, b) in [(3, 5), (0, 8), (6, 2)] {
        assert_eq!(verify_lane_ivc(&key, 3, &joined[..a], &joined[8 - b..], Some(&honest)), Err(IvcReject::StateWidth), "{a} and {b} elements");
    }
    assert_eq!(verify_lane_ivc(&key, 3, &z0, &zn, None), Err(IvcReject::Steps), "no proof of 3 steps");
    assert_eq!(verify_lane_ivc(&key, 0, &z0, &z0, Some(&honest)), Err(IvcReject::Steps), "a proof of no steps");
    assert_eq!(verify_lane_ivc(&key, 0, &z0, &zn, None), Err(IvcReject::Steps), "no steps to another state");
    for endpoint in [&z0[..0], &z0[..3], &[Fq::ZERO; 5][..]] {
        assert_eq!(verify_lane_ivc(&key, 0, endpoint, endpoint, None), Err(IvcReject::StateWidth));
    }

    check("kind 9, retired", 3, &|b| b[3] = 9, IvcReject::Encoding);
    check("the last byte cut", 3, &|b| b.truncate(b.len() - 1), IvcReject::Encoding);
    check("one witness entry more", 3, &|b| b.extend([0; codec::RQ_BYTES]), IvcReject::Encoding);
    check("a word of q in U_n", 3, &q_at(o.acc), IvcReject::Encoding);
    check("a word of q in the input state", 3, &q_at(o.input), IvcReject::Encoding);
    check("a word of q in the witness", 3, &q_at(o.witness), IvcReject::Encoding);

    check("U_n's commitment", 3, &plus_one(o.acc), IvcReject::OutputHash);
    // `K`, `s = 4` vectors of 64 elements of E, comes before `Ŷ`, `β`, `e` and `u`, 5 ring elements.
    check("U_n's K", 3, &plus_one(o.input - 8 * (5 * D + 2 * D * 4)), IvcReject::OutputHash);
    check("the output state", 3, &plus_one(o.output), IvcReject::OutputHash);
    check("the proof of 3 steps as 2", 2, &|_| (), IvcReject::OutputHash);
    assert_eq!(verify_lane_ivc(&key, 3, &z0, &z0, Some(&honest)), Err(IvcReject::OutputHash), "another final state");

    check("the input state", 3, &plus_one(o.input), IvcReject::Step(Reject::FinalCheck));
    check("the fresh commitment", 3, &plus_one(o.fresh), IvcReject::Step(Reject::FinalCheck));
    check("a proof word", 3, &plus_one(o.proof), IvcReject::Step(Reject::FinalCheck));
    check("a proof word of q", 3, &q_at(o.proof), IvcReject::Step(Reject::NonCanonicalWord { word: 0 }));
    // A proof for 65 steps whose output state is the state hash at 65: U_65 is at fold index 64.
    let at_65 = |b: &mut Vec<u8>| {
        let x = key.state_hash(65, &z0, &zn, p.running());
        b[o.output..o.output + 8 * x.len()].copy_from_slice(&x.iter().flat_map(|w| w.get().to_le_bytes()).collect::<Vec<_>>());
    };
    check("65 steps", 65, &at_65, IvcReject::Step(Reject::IndexAtCap));

    check("the fold's F", 3, &plus_one(o.f), IvcReject::FinalCheck);
    check("a witness entry", 3, &plus_one(o.witness), IvcReject::FinalCheck);
    check("the last witness entry", 3, &|b| { let at = b.len() - 8; word_plus_one(b, at) }, IvcReject::FinalCheck);
}

#[test]
fn assembly_derived_setups_preserve_the_relation_and_key_seed() {
    let (assembly, independent) = tiny(counter::circuit());
    let key = LaneIvcKey::new(assembly.clone(), [1; 32]);
    let other_seed = LaneIvcKey::new(assembly.clone(), [2; 32]);
    let setup = key.prover_setup();
    assert!(core::ptr::eq(assembly.layout(), setup.layout()));
    assert!(!core::ptr::eq(assembly.layout(), independent.layout()));
    assert!(assembly.is_set_up_by(&independent));
    let (equivalent, _) = tiny(counter::circuit());
    assert!(!core::ptr::eq(equivalent.layout(), setup.layout()));
    assert!(equivalent.is_set_up_by(&setup));
    let (other, _) = tiny_with(2, counter::circuit(), TINY);
    assert_eq!(other.layout(), assembly.layout());
    assert!(!other.is_set_up_by(&setup));

    let cpu = Cpu::default();
    let z0 = [Fq::ZERO; 4];
    let mut run = LaneIvc::start(&assembly, &setup, &cpu, &z0).unwrap();
    run.step(&[]).unwrap();
    let zn = run.state().to_vec();
    let bytes = run.finish().unwrap().unwrap().to_bytes();
    assert!(verify_lane_ivc(&key, 1, &z0, &zn, Some(&bytes)).is_ok());
    assert_ne!(key.lane_key().pp(), other_seed.lane_key().pp());
    assert!(verify_lane_ivc(&other_seed, 1, &z0, &zn, Some(&bytes)).is_err());
}

/// The setup must be the assembly's CCS's on its layout, under the package's profile.
/// `LaneIvc::start` refuses a setup under another cap of folds, κ or `b`, a setup of `F'` alone, of
/// the counter on a circuit whose one cell differs, of another application, or of the assembly's
/// CCS on another layout, and a package whose input slot is not `F'`'s on the lane cube;
/// `LaneAssembly::new` refuses a slot without `z_{i+1}` and a square CCS. The verifier's key takes
/// the package's profile.
#[test]
fn ivc_lane_start_refuses_a_foreign_setup() {
    let (assembly, setup) = tiny(counter::circuit());
    let cpu = Cpu::default();
    let start = |a: &LaneAssembly, s: &LaneSetup| LaneIvc::start(a, s, &cpu, &[Fq::ZERO; 4]).err();
    assert_eq!(start(&assembly, &setup), None, "the assembly's own");
    for other in [TINY.with_max_folds(10), TINY.with_max_folds(65), TINY.with_kappa(3), TINY.with_nc_b(1)] {
        let foreign = LaneSetup::new(assembly.to_ccs(), assembly.layout().clone(), other, KeySpec::Seed([1; 32])).expect("a setup");
        assert_eq!(start(&assembly, &foreign), Some(IvcError::Profile { expected: TINY, found: other }), "{other:?}");
    }
    let alone = LaneSetup::new(assembly.package().ccs().clone(), assembly.layout().clone(), TINY, KeySpec::Seed([1; 32])).expect("a setup");
    assert_eq!(start(&assembly, &alone), Some(IvcError::ForeignSetup), "F' alone");
    assert_eq!(start(&assembly, &tiny_with(2, counter::circuit(), TINY).1), Some(IvcError::ForeignSetup), "another circuit");
    assert_eq!(start(&assembly, &tiny(ignores_z3()).1), Some(IvcError::ForeignSetup), "another application");
    let (columns, m) = (assembly.layout().columns(), assembly.layout().m());
    let (head, own) = assembly.layout().spans().expect("a span layout");
    let forty = LaneSetup::new(assembly.to_ccs(), Layout::from_spans(columns, m, 40, head, own).expect("a layout"), TINY, KeySpec::Seed([1; 32])).expect("a setup");
    assert_eq!(start(&assembly, &forty), Some(IvcError::ForeignSetup), "40 digits a column");
    let inputs = assembly.package().inputs();
    let wider = super::on_fields(tiny_circuit(1, inputs + 1, TINY), counter::circuit()).expect("attaches");
    assert_eq!(start(&wider, &setup_of(&wider, [1; 32])), Some(IvcError::Slot { expected: inputs, found: inputs + 1 }));
    let short = super::on_fields(tiny_circuit(1, slot_head(4) + 3 * 4 - 1, TINY), counter::circuit()).err();
    assert_eq!(short, Some(AssemblyError::Slot), "no room for z_(i+1)");
    let square = Package::from_bytes(&row_ccs(1 << 11, [], 4).to_bytes(), &[], inputs).expect("loads");
    assert_eq!(super::on_fields(square, counter::circuit()).err(), Some(AssemblyError::Cube), "a square CCS");
    assert_eq!(LaneIvcKey::new(assembly, [1; 32]).lane_key().shape().profile(), TINY, "the key's");
}

/// An application may ignore a state value, since `F'`'s state hash binds `z_i` whatever the
/// block reads. `ignores_z3` builds and attaches, one step of it verifies, and its proof does not
/// verify from a `z_0` that differs only in `z_3`.
#[test]
fn an_application_may_ignore_a_state_value() {
    let block = ignores_z3();
    assert!(block.ccs().matrices().iter().flatten().all(|c| c.col != 4), "no cell reads z_3's column");
    let (assembly, setup) = tiny(block);
    let cpu = Cpu::default();
    let (z0, z1) = ([1, 2, 3, 4].map(Fq::reduce), [2, 3, 4, 1].map(Fq::reduce));
    let mut ivc = LaneIvc::start(&assembly, &setup, &cpu, &z0).expect("starts");
    ivc.step(&[]).expect("step 0");
    assert_eq!(ivc.state(), &z1, "the application's next state");
    let proof = ivc.finish().expect("the final fold").expect("a proof").to_bytes();
    let key = LaneIvcKey::new(assembly, [1; 32]);
    assert_eq!(verify_lane_ivc(&key, 1, &z0, &z1, Some(&proof)), Ok(()), "one honest step");
    let other = [1, 2, 3, 5].map(Fq::reduce);
    assert_eq!(verify_lane_ivc(&key, 1, &other, &z1, Some(&proof)), Err(IvcReject::OutputHash), "another z_3 in z_0");
}

/// A block of `n` checked bits `b_j`, a value `f` that is a bit by meaning and has no row, and the
/// field values `x`, `x^7` (`assert_pow7`) and `p = x·b_0` (`assert_mul`), in that order of
/// private inputs, with `z_{i+1} = z_i + (1, x, f, p)`, and its spans: a lane for each bit and
/// `f`, a field span for each field value.
fn packed_block(n: usize) -> (StepCircuit, Vec<Span>) {
    let mut b = StepBuilder::new(Row, 4, n + 4);
    let (z, w) = (b.input_state(), b.private_inputs());
    for &bit in &w[..n] {
        b.assert_mul(bit, bit, bit);
    }
    let [f, x, x7, p] = [w[n], w[n + 1], w[n + 2], w[n + 3]];
    b.assert_pow7(x, x7);
    b.assert_mul(x, w[0], p);
    let next: [Affine; 4] = [z[0] + Fq::ONE, [(z[1], Fq::ONE), (x, Fq::ONE)].into_iter().collect(), z[2] + f, z[3] + p];
    let spans = [vec![Span::Lane; n + 1], vec![Span::Field; 3]].concat();
    (b.finish(&next).expect("a well-formed step"), spans)
}

/// Step `i`'s private inputs for [`packed_block`]: `b_j` is bit `j` of `j + i`, `f` as given.
fn packed_inputs(n: usize, i: u64, f: u64) -> Vec<Secret<Fq>> {
    let x = Fq::reduce(i + 2);
    let b0 = Fq::reduce(i & 1);
    let bits = (0..n as u64).map(|j| Fq::reduce((j + i) & 1));
    bits.chain([Fq::reduce(f), x, pgl_arith::ring::pow(&x, 7), x * b0]).map(Secret::new).collect()
}

#[cfg(feature = "compress")]
#[test]
#[ignore = "loads both full-size lane packages and the pinned compression key"]
fn ivc_one_step_batches_fit_the_direct_layout() {
    use crate::compress::{CompressError, ProverKey, key::{SEED, V1_BLOCKS}, layout::CAPACITY};

    let (prover, _) = ProverKey::deferred_pinned(&SEED, V1_BLOCKS).unwrap();
    for package in [lane_v1().clone(), compact_fprime()] {
        let counter = counter::circuit();
        let fields = counter.fields();
        let blocks = vec![(counter, fields), packed_block(64)];
        let assemblies = LaneAssembly::batch(package, blocks).unwrap();
        let keys: Vec<_> = assemblies.into_iter().map(|assembly| LaneIvcKey::new(assembly, SEED)).collect();
        let mut runs = [(&keys[0], 1); 33];
        runs[1] = (&keys[1], 1);
        assert_eq!(prover.check_lane_layout(&runs), Ok(()));
        runs[1].1 = 2;
        assert_eq!(prover.check_lane_layout(&runs), Err(CompressError::Layout(CAPACITY)));
    }
}

/// DR-033's span layout on the tiny circuit of `2^11` ring elements, the lanes in column order:
/// `F'`'s columns on 41 lanes each, then the block's bits, as many as leave one of `2^12`
/// columns, and `f` on one lane each and its three field values on 41 each (`spanLayoutC`), some
/// across two elements, so the assembled CCS has `2^12` columns, more than the witness's elements,
/// which 41 lanes an own column refuse. Three steps prove and verify, a final state that is not
/// the run's is refused, a setup on another layout of the same CCS is foreign, and an `f` of 2,
/// which its lane cannot hold and no row checks, makes the fold fail. Too few elements, or a span
/// too few, are refused at the assembly.
#[test]
fn ivc_lane_span_layout() {
    let inputs = tiny(counter::circuit()).0.package().inputs();
    let package = tiny_circuit(1, inputs, TINY);
    let at = |a: &LaneAssembly| *a.interface();
    let (probe, spans) = packed_block(64);
    let n = (1 << 12) - at(&LaneAssembly::new(package.clone(), probe, &spans).expect("a small block fits")).first_column - 5;
    let (block, spans) = packed_block(n);
    assert_eq!(LaneAssembly::new(package.clone(), block.clone(), &spans[1..]).err(), Some(AssemblyError::Spans { expected: n + 4, found: n + 3 }));
    let assembly = LaneAssembly::new(package.clone(), block.clone(), &spans).expect("the block fits on its spans");
    let (head, layout) = (at(&assembly).first_column, assembly.layout());
    let all_fields = super::on_fields(package.clone(), block.clone()).err();
    assert_eq!(all_fields, Some(AssemblyError::Elements { needed: (41 * (head - 1 + n + 4)).div_ceil(D), size: 1 << 11 }), "41 lanes an own column");

    assert_eq!((layout.m(), layout.columns(), assembly.to_ccs().summary().log_cols()), (1 << 11, 1 << 12, 12), "2^12 columns on 2^11 elements");
    let lane = |l: usize| (l / D, l % D);
    let first = 41 * (head - 1);
    assert_eq!(layout.span(head - 1).collect::<Vec<_>>(), (first - 41..first).map(lane).collect::<Vec<_>>(), "F''s last column on its 41 lanes");
    for j in [0, 63, 64, n - 1] {
        assert_eq!(layout.span(head + j).collect::<Vec<_>>(), [lane(first + j)], "bit {j}, after F''s columns");
    }
    assert_eq!(layout.span(head + n).collect::<Vec<_>>(), [lane(first + n)], "f after the bits");
    let mut straddle = 0;
    for k in 0..3 {
        let from = first + n + 1 + 41 * k;
        assert_eq!(layout.span(head + n + 1 + k).collect::<Vec<_>>(), (from..from + 41).map(lane).collect::<Vec<_>>(), "field value {k} on the next 41 lanes");
        straddle += usize::from(from / D != (from + 40) / D);
    }
    assert!(straddle > 0, "a field value across two elements");
    assert_eq!((layout.width(head + n + 4), layout.width(layout.columns() - 1)), (0, 0), "the columns after the block's on no lane");

    let key = LaneIvcKey::new(assembly.clone(), [1; 32]);
    let setup = key.prover_setup();
    assert_eq!(setup.live_elements(), (first + n + 1 + 3 * 41).div_ceil(D), "the witness reaches the block's last element");
    let cpu = Cpu::default();
    let z0 = [Fq::ZERO; 4];
    let mut ivc = LaneIvc::start(&assembly, &setup, &cpu, &z0).expect("starts");
    for i in 0..3 {
        ivc.step(&packed_inputs(n, i, i & 1)).unwrap_or_else(|e| panic!("step {i}: {e:?}"));
    }
    let zn = ivc.state().to_vec();
    assert_eq!(zn, [3, 2 + 3 + 4, 1, 3].map(Fq::reduce), "three steps: x = 2, 3, 4 and p = x·b_0 = 0, 3, 0");
    let proof = ivc.finish().expect("the final fold").expect("a proof").to_bytes();
    assert_eq!(verify_lane_ivc(&key, 3, &z0, &zn, Some(&proof)), Ok(()), "three honest steps on the span layout");
    assert_eq!(verify_lane_ivc(&key, 3, &z0, &z0, Some(&proof)), Err(IvcReject::OutputHash), "another final state");

    let f_field = [vec![Span::Lane; n], vec![Span::Field; 4]].concat();
    let other = LaneAssembly::new(package, block, &f_field).expect("fits");
    assert_eq!(LaneIvc::start(&assembly, &setup_of(&other, [1; 32]), &cpu, &z0).err(), Some(IvcError::ForeignSetup), "the same CCS on another layout");

    let mut ivc = LaneIvc::start(&assembly, &setup, &cpu, &z0).expect("starts");
    ivc.step(&packed_inputs(n, 0, 2)).expect("no row checks f");
    assert_eq!(ivc.finish().err(), Some(IvcError::Prove(crate::prover::ProveError::RoundSum)), "f = 2 does not fit its lane");
}

/// `LaneIvc::finish` moves the run's witness into the final proof (`LaneRunState::into_rings`). A
/// copy would hold it twice. Rust declassifies a vector in its own buffer but does not promise to,
/// so this fails if a toolchain stops.
#[test]
fn the_lane_final_proof_takes_the_runs_own_witness() {
    let (_, setup) = tiny(counter::circuit());
    let state = LaneRunState::initial(&setup, &Cpu::default()).expect("the run starts");
    let mut at = 0;
    state.witness().read(&mut |w| at = w.as_ptr() as usize).expect("the CPU reads in place");
    let witness = state.into_rings().expect("the CPU gives up its buffer");
    assert_eq!(witness.as_ptr() as usize, at);
}

#[test]
#[ignore = "three compact folds at 2^19 elements: run in release"]
fn ivc_compact_three_steps_bind_the_chain_state() {
    let assembly = compact_chain_assembly();
    let key = LaneIvcKey::new(assembly.clone(), [0; 32]);
    let setup = key.prover_setup();
    let cpu = Cpu::default();
    let z0 = golden("z0");
    let mut ivc = LaneIvc::start(&assembly, &setup, &cpu, &z0).unwrap();
    let mut expected = z0.clone();
    for _ in 0..3 {
        ivc.step(&[]).unwrap();
        expected = chain_step(&expected);
    }
    let proof = ivc.finish().unwrap().unwrap().to_bytes();
    assert_eq!(verify_lane_ivc(&key, 3, &z0, &expected, Some(&proof)), Ok(()));
    expected[0] += Fq::ONE;
    assert_eq!(verify_lane_ivc(&key, 3, &z0, &expected, Some(&proof)), Err(IvcReject::OutputHash));
}

/// Three honest steps of the reference application at v1: the final proof reads back, verifies,
/// is refused as two steps or with a changed witness entry, and its size, each step's time and the
/// verification's are printed.
///
/// `cargo test --release -p protogalattice --lib ivc_lane_three_steps_at_v1 -- --ignored --nocapture`
#[test]
#[ignore = "three folds at 2^19 elements: run in release"]
fn ivc_lane_three_steps_at_v1() {
    let key = v1_key();
    let cpu = Cpu::default();
    let z0 = golden("z0");
    let mut ivc = LaneIvc::start(v1_assembly(), v1_setup(), &cpu, &z0).expect("starts");
    for i in 0..3 {
        let t = Instant::now();
        ivc.step(&[]).expect("an honest step");
        std::println!("lane IVC step {i}: {:.3} s", t.elapsed().as_secs_f64());
    }
    let z3 = ivc.state().to_vec();
    assert_eq!(z3, chain_step(&chain_step(&chain_step(&z0))), "three steps of the chain");
    let t = Instant::now();
    let proof = ivc.finish().expect("the final fold").expect("a proof");
    std::println!("lane IVC finish: {:.3} s", t.elapsed().as_secs_f64());
    let bytes = proof.to_bytes();
    assert_eq!(LaneFinalProof::from_bytes(key, 3, &bytes).as_ref(), Ok(&proof), "the bytes read back");
    let t = Instant::now();
    assert_eq!(verify_lane_ivc(key, 3, &z0, &z3, Some(&bytes)), Ok(()), "three honest steps");
    std::println!("lane IVC verification: {:.3} s", t.elapsed().as_secs_f64());
    assert_eq!(verify_lane_ivc(key, 2, &z0, &z3, Some(&bytes)), Err(IvcReject::OutputHash), "three steps' proof as two");
    let mut changed = bytes.clone();
    word_plus_one(&mut changed, offsets(key).witness);
    assert_eq!(verify_lane_ivc(key, 3, &z0, &z3, Some(&changed)), Err(IvcReject::FinalCheck), "a witness entry");
    let s = key.lane_key().shape();
    let elements = v1_setup().live_elements();
    assert_eq!(bytes.len(), offsets(key).witness + codec::RQ_BYTES * elements, "header, U_n, the input state, the bundle and {elements} witness entries");
    std::println!("lane final proof after 3 steps: {} bytes ({} of U_n, {} of the bundle's proof, {} of the witness's {elements} elements), m = {}", bytes.len(), 8 * LaneAccInstance::word_count(s), key.lane_key().proof_len(), codec::RQ_BYTES * elements, s.m());
}

/// The cap at v1: 64 honest steps of the reference application, the 65th refused, and the final
/// proof of 64 verifies.
#[test]
#[ignore = "64 folds at 2^19 elements: run in release"]
fn ivc_lane_cap_at_v1() {
    let key = v1_key();
    let cpu = Cpu::default();
    let z0 = golden("z0");
    let mut ivc = LaneIvc::start(v1_assembly(), v1_setup(), &cpu, &z0).expect("starts");
    for i in 0..64 {
        ivc.step(&[]).unwrap_or_else(|e| panic!("step {i}: {e:?}"));
    }
    let z64 = ivc.state().to_vec();
    assert_eq!(ivc.step(&[]), Err(IvcError::Full), "the 65th step");
    assert_eq!((ivc.steps(), ivc.state()), (64, &z64[..]), "and the run is as it was");
    let bytes = ivc.finish().expect("the 64th fold").expect("a proof").to_bytes();
    assert_eq!(verify_lane_ivc(key, 64, &z0, &z64, Some(&bytes)), Ok(()), "64 honest steps");
}

/// Three steps of `inverse` at v1, with a rejected one between them that leaves
/// the run as it was, and the final proof under the assembly's key. The reference application's key
/// rejects it: its block has other columns, so the witness has another length. Before the run,
/// `LaneIvc::start` refuses a setup on `F'` alone and the reference application's.
#[test]
#[ignore = "three folds at 2^19 elements: run in release"]
fn ivc_lane_small_application() {
    let assembly = super::on_fields(lane_v1().clone(), inverse::circuit()).expect("the block fits");
    let key = LaneIvcKey::new(assembly.clone(), seed());
    let setup = key.prover_setup();
    let cpu = Cpu::default();
    let z0 = [1, 2, 3, 4].map(Fq::reduce);
    let inputs = |a: u64| [Secret::new(Fq::reduce(a)), Secret::new(Fq::reduce(a).inv())];

    let alone = LaneSetup::new(lane_v1().ccs().clone(), assembly.layout().clone(), Profile::V1, KeySpec::Seed(seed())).expect("F''s own setup");
    for (foreign, name) in [(&alone, "F' alone"), (v1_setup(), "the reference application's")] {
        assert_eq!(LaneIvc::start(&assembly, foreign, &cpu, &z0).err(), Some(IvcError::ForeignSetup), "a setup on {name}");
    }

    let mut ivc = LaneIvc::start(&assembly, &setup, &cpu, &z0).expect("starts");
    ivc.step(&inputs(5)).expect("step 0");
    let wrong = ivc.step(&[Secret::new(Fq::reduce(7)), Secret::new(Fq::ONE)]);
    assert_eq!(wrong, Err(IvcError::Execute(ExecuteError::Unsatisfied)), "7 · 1 is not 1");
    assert_eq!(ivc.steps(), 1, "and the run is as it was");
    ivc.step(&inputs(7)).expect("step 1");
    ivc.step(&inputs(9)).expect("step 2");

    let zn = [5, 7, 9].map(Fq::reduce).iter().fold(z0, |z, &a| [z[0] + a, z[1] * a, z[2] + z[3], z[3] + Fq::ONE]);
    assert_eq!(ivc.state(), &zn, "the application's state after three steps");
    let proof = ivc.finish().expect("the final fold").expect("a proof").to_bytes();
    assert_eq!(verify_lane_ivc(&key, 3, &z0, &zn, Some(&proof)), Ok(()), "three honest steps");
    assert_eq!(verify_lane_ivc(&key, 3, &z0, &z0, Some(&proof)), Err(IvcReject::OutputHash), "another final state");
    assert_eq!(verify_lane_ivc(v1_key(), 3, &z0, &zn, Some(&proof)), Err(IvcReject::Encoding), "another application");
}

/// The same on Lean's own package, which is v1's. `LaneIvc::start` refuses a setup of the
/// reference application's assembly under a cap of 10 or 65 folds, or under κ = 2, and the
/// verifier's key is v1's.
#[test]
#[ignore = "a pp pass at 2^19 elements per setup: run in release"]
fn ivc_start_refuses_another_profile_at_v1() {
    assert_eq!((lane_v1().profile(), v1_assembly().profile()), (Profile::V1, Profile::V1), "Lean's package is v1's");
    let cpu = Cpu::default();
    let z0 = golden("z0");
    for other in [Profile::V1.with_max_folds(10), Profile::V1.with_max_folds(65), Profile::V1.with_kappa(2)] {
        let foreign = LaneSetup::new(v1_assembly().to_ccs(), v1_assembly().layout().clone(), other, KeySpec::Seed(seed())).expect("a setup of the assembly's CCS");
        assert_eq!(LaneIvc::start(v1_assembly(), &foreign, &cpu, &z0).err(), Some(IvcError::Profile { expected: Profile::V1, found: other }), "{other:?}");
    }
    assert_eq!((v1_setup().verifier_key().shape().profile(), v1_key().lane_key().shape().profile()), (Profile::V1, Profile::V1), "the setup's and the key's");
}

/// One recursive step on the lane cube at v1, on Lean's package with the reference application:
/// the setup's time, the CPU backend's computed peak of a fold of the golden base step's assignment
/// (`lane_step_bytes`, read from its refusal under a budget of 1 byte), then steps 1 to 7 of one
/// run, each the lane fold of the last assignment, then `F'`'s witness program and row check. Each
/// time is one call, the fold's self-verification included. The measured peak is the process's,
/// `/usr/bin/time -l` on the test binary.
///
/// `cargo test --release -p protogalattice --lib lane_recursive_step_time_at_v1 -- --ignored --nocapture`
#[test]
#[ignore = "eight IVC steps at 2^19 elements: run in release"]
fn lane_recursive_step_time_at_v1() {
    let cpu = Cpu::default();
    let t = Instant::now();
    let setup = v1_setup();
    std::println!("lane IVC setup: {:.3} s", t.elapsed().as_secs_f64());
    let mut state = LaneRunState::initial(setup, &cpu).expect("the run starts");
    let z = crate::backend::Assignment::new(words(&package_file(&lane_package_meta(), "assignment")).into_iter().map(fq).collect());
    match crate::prover::prove_lane(setup, &Cpu::with_memory_limit(1), &mut state, z) {
        Err(crate::prover::ProveError::Backend(crate::backend::BackendError::TooLarge { what, bytes, .. })) => std::println!("lane IVC fold's {what}: {bytes} bytes at its peak (computed)"),
        other => panic!("a budget of 1 byte refuses the fold: {other:?}"),
    }
    drop(state);
    let mut ivc = LaneIvc::start(v1_assembly(), setup, &cpu, &golden("z0")).expect("starts");
    ivc.step(&[]).expect("step 0, no fold");
    let mut times: Vec<f64> = (1..=7)
        .map(|i| {
            let t = Instant::now();
            ivc.step(&[]).unwrap_or_else(|e| panic!("step {i}: {e:?}"));
            let s = t.elapsed().as_secs_f64();
            std::println!("step {i}: {s:.3} s");
            s
        })
        .collect();
    times.sort_by(f64::total_cmp);
    std::println!("lane IVC step: median {:.3} s, from {:.3} to {:.3} s, m = {}, live elements {}", times[3], times[0], times[6], setup.verifier_key().shape().m(), setup.live_elements());
}

#[test]
fn changing_cpu_budget_keeps_the_proof() {
    let (assembly, setup) = tiny(counter::circuit());
    let single = Cpu::default().with_threads(1);
    let full = Cpu::default().with_threads(2);
    let z0 = [Fq::ZERO; 4];
    let run = |change| {
        let mut ivc = LaneIvc::start(&assembly, &setup, &single, &z0).unwrap();
        ivc.step(&[]).unwrap();
        ivc.step(&[]).unwrap();
        if change { ivc.use_cpu(&full).unwrap(); }
        ivc.step(&[]).unwrap();
        ivc.finish().unwrap().unwrap().to_bytes()
    };
    let reference = run(false);
    let switched = run(true);
    assert_eq!(switched, reference);
    let key = LaneIvcKey::new(assembly, [1; 32]);
    assert_eq!(verify_lane_ivc(&key, 3, &z0, &[Fq::reduce(3); 4], Some(&switched)), Ok(()));
}

#[cfg(feature = "compress")]
#[test]
fn prepared_key_preserves_the_two_step_proof_bytes() {
    let (assembly, mut setup) = tiny(counter::circuit());
    let cpu = Cpu::default().with_threads(2);
    let from = [Fq::ZERO; 4];
    let prove = |setup: &LaneSetup| {
        let mut run = LaneIvc::start(&assembly, setup, &cpu, &from).unwrap();
        run.step(&[]).unwrap();
        run.step(&[]).unwrap();
        run.finish().unwrap().unwrap().to_bytes()
    };
    let baseline = prove(&setup);
    let mut key = super::compress::seeded_prefix([1; 32], setup.key().kappa(), 5);
    assert!(setup.share_commitment_key(&key));
    assert!(key.prepare_evaluations(setup.live_elements(), usize::MAX) > 0);
    let bytes = prove(&setup);
    assert_eq!(bytes, baseline);
    verify_lane_ivc(&LaneIvcKey::new(assembly, [1; 32]), 2, &from, &[fq(2); 4], Some(&bytes)).unwrap();
}

#[cfg(feature = "compress")]
mod ivc_joint_memory;

#[test]
fn lane_checkpoint_preserves_pending_private_columns_and_future_folds() {
    let (assembly, setup) = tiny(inverse::circuit());
    let (restored, fresh_setup) = tiny(inverse::circuit());
    let cpu = Cpu::default();
    let other_cpu = Cpu::default();
    let z0 = [1, 2, 3, 4].map(fq);
    let mut direct = LaneIvc::start(&assembly, &setup, &cpu, &z0).unwrap();
    let mut resumed = LaneIvc::start(&restored, &fresh_setup, &other_cpu, &z0).unwrap();
    for a in [fq(5), fq(7), fq(9)] {
        let bytes = direct.checkpoint().unwrap();
        assert_eq!(resumed.checkpoint().unwrap(), bytes);
        assert!(bytes.len() < setup.verifier_key().shape().m() * codec::RQ_BYTES);
        resumed = LaneIvc::resume(&restored, &fresh_setup, &other_cpu, &bytes).unwrap();
        assert_eq!(resumed.initial_state(), z0);
        assert_eq!(resumed.state(), direct.state());
        assert_eq!(resumed.steps(), direct.steps());
        let inputs = [Secret::new(a), Secret::new(a.inv())];
        direct.step(&inputs).unwrap();
        resumed.step(&inputs).unwrap();
    }
    let zn = resumed.state().to_vec();
    let expected = direct.finish().unwrap().unwrap().to_bytes();
    let proof = resumed.finish().unwrap().unwrap().to_bytes();
    assert_eq!(proof, expected);
    let key = LaneIvcKey::new(assembly, [1; 32]);
    verify_lane_ivc(&key, 3, &z0, &zn, Some(&proof)).unwrap();
}

#[test]
fn lane_checkpoint_rejects_malformed_or_foreign_state() {
    let (assembly, setup) = tiny(counter::circuit());
    let cpu = Cpu::default();
    let mut run = LaneIvc::start(&assembly, &setup, &cpu, &[Fq::ZERO; 4]).unwrap();
    run.step(&[]).unwrap();
    run.step(&[]).unwrap();
    let bytes = run.checkpoint().unwrap();
    let reject = |b: &[u8]| assert!(LaneIvc::resume(&assembly, &setup, &cpu, b).is_err());
    reject(&bytes[..bytes.len() - 1]);
    let mut extra = bytes.clone();
    extra.push(0);
    reject(&extra);
    let mut version = bytes.clone();
    version[4] += 1;
    reject(&version);
    let mut witness = bytes.clone();
    set_q(&mut witness, bytes.len() - 8);
    reject(&witness);
    let mut count = bytes.clone();
    let header = 6 + 3 * 4 + 4 * 8;
    count[header..header + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    reject(&count);
    let mut state = bytes.clone();
    word_plus_one(&mut state, header + 4);
    reject(&state);
    let mut accumulator = bytes.clone();
    word_plus_one(&mut accumulator, header + 4 + 4 * codec::WORD_BYTES);
    reject(&accumulator);
    let key = setup.verifier_key();
    let slot = key.protocol().word_count(key.shape()) + 1 + 2 * key.shape().state_width();
    let mut prior_state = bytes.clone();
    word_plus_one(&mut prior_state, header + 4 + (4 + slot + slot_head(4) + 4) * codec::WORD_BYTES);
    reject(&prior_state);
    let other = setup_of(&assembly, [2; 32]);
    assert!(LaneIvc::resume(&assembly, &other, &cpu, &bytes).is_err());
    let (foreign, foreign_setup) = tiny(ignores_z3());
    assert!(LaneIvc::resume(&foreign, &foreign_setup, &cpu, &bytes).is_err());
    assert!(LaneIvc::resume(&foreign, &setup, &cpu, &bytes).is_err());
}
