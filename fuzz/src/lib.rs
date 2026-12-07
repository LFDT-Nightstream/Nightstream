use std::borrow::Cow;
use std::sync::OnceLock;

use pgl_testvec::{Case, LANE_GOLDEN, LANE_RUN, Value, circuit_files, lane_package_meta, load_in, load_json, sha256_hex, vectors_dir};
use protogalattice::circuits::chain;
use protogalattice::compress::VerificationKey;
use protogalattice::{
    Affine, Application, Ccs, Cell, Commitment, CompressedFinalProof, E, Fq, LaneAccInstance, LaneAccumulator, LaneAssembly, LaneBundle, LaneFinalProof, LaneGenerators, LaneIvcKey, LaneKey, Package,
    PpDigest, Profile, Row, Rq, RunStatement, IvcReject, StepBuilder, StepCircuit, Term, verify_lane_ivc, verify_lane_ivc_compressed,
};

const RUN_LABEL: &str = "state_three_steps";

pub struct Step {
    pub acc: LaneAccumulator,
    pub input_state: Vec<Fq>,
    pub bundle: LaneBundle,
}

pub struct Fixture {
    pub key: LaneKey,
    pub steps: Vec<Step>,
    pub final_acc: LaneAccumulator,
}

pub fn fixture() -> &'static Fixture {
    static FIXTURE: OnceLock<Fixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let run = run_case(LANE_RUN, RUN_LABEL);
        let key = run_key(&run);
        let steps: Vec<Step> = run
            .list("steps")
            .iter()
            .map(|step| {
                let acc = accumulator(&key, step.u64("index") as u32, &step.sub("acc"));
                let fresh = Commitment::new(&key, rqs(step, "fresh_cm")).expect("κ ring elements");
                Step { acc, input_state: fqs(step, "inputs"), bundle: LaneBundle::new(fqs(step, "outputs"), fresh, step.hex("proof")) }
            })
            .collect();
        let final_acc = accumulator(&key, steps.len() as u32, &run.sub("final_acc"));
        Fixture { key, steps, final_acc }
    })
}

pub struct IvcFixture {
    pub key: LaneIvcKey,
    /// The run's steps, its start state and its final state.
    pub steps: u32,
    pub z0: Vec<Fq>,
    pub zn: Vec<Fq>,
    /// The run's final proof, `vectors/ivc/final_v1.bin`.
    pub final_proof: Vec<u8>,
    /// The bytes of the final proof before its witness: the header and the last fold.
    pub fold_len: usize,
}

impl IvcFixture {
    /// `prefix`, then the run's final proof from `prefix`'s length on, when `prefix` is shorter.
    /// A final proof at v1 is 56.8 MB, and libFuzzer's inputs stay under 1 MiB.
    pub fn completed<'a>(&self, prefix: &'a [u8]) -> Cow<'a, [u8]> {
        match self.final_proof.get(prefix.len()..) {
            Some(rest) if !rest.is_empty() => Cow::Owned([prefix, rest].concat()),
            _ => Cow::Borrowed(prefix),
        }
    }
}

/// The IVC fixture: Lean's `F'` on the lane cube at v1 (`vectors/lane_package/`) with the reference
/// block attached, under the seed of `vectors/ivc/`, whose run of 64 steps it holds.
pub fn ivc_fixture() -> &'static IvcFixture {
    static FIXTURE: OnceLock<IvcFixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let vector = load_json("ivc/ivc_v1.json");
        let package = {
            let (ccs, witness, inputs) = circuit_files(&lane_package_meta());
            Package::from_bytes(&ccs, &witness, inputs).expect("Lean's package loads")
        };
        let block = Application::from(chain::circuit());
        let spans = block.fields();
        let assembly = LaneAssembly::new(package, block, &spans).expect("the reference block fits");
        let key = LaneIvcKey::new(assembly, seed(&vector));
        let pp: Vec<u8> = key.lane_key().pp().words().iter().flat_map(|w| w.get().to_le_bytes()).collect();
        assert_eq!(pp, hex(text(&vector, "pp")), "the key's pp is the vector's");
        let steps = vector["steps"].as_u64().expect("the vector's steps") as u32;
        let states = vector["states"].as_array().expect("the vector's states");
        let state = |i: usize| states[i].as_array().expect("a state").iter().map(|v| fq(v.as_str().and_then(|s| s.parse().ok()).expect("a decimal word"))).collect();
        let final_proof = pinned_bin(&vector, "ivc/final_v1.bin");
        let fold_len = vector["offsets"]["witness"].as_u64().expect("the witness's offset") as usize;
        IvcFixture { key, steps, z0: state(0), zn: state(steps as usize), final_proof, fold_len }
    })
}

/// v1's pinned verification key of the compression (DR-028), of `vectors/ivc/`'s seed, for the IVC
/// fixture's `2^19` blocks.
pub fn compression_key() -> &'static VerificationKey {
    static KEY: OnceLock<VerificationKey> = OnceLock::new();
    KEY.get_or_init(|| {
        let blocks = ivc_fixture().key.lane_key().shape().m();
        VerificationKey::new(&seed(&load_json("ivc/ivc_v1.json")), blocks).expect("v1's pinned key")
    })
}

/// `Package::from_bytes`'s inputs as one fuzz input: the input columns (LE2), the CCS's length
/// in bytes (LE4), the CCS, then the witness program. The input count is the caller's, never
/// untrusted, so it stays small.
pub struct PackageCall<'a> {
    pub inputs: usize,
    pub ccs: &'a [u8],
    pub witness: &'a [u8],
}

impl<'a> PackageCall<'a> {
    pub fn parse(data: &'a [u8]) -> Option<PackageCall<'a>> {
        let (inputs, rest) = data.split_first_chunk::<2>()?;
        let (len, rest) = rest.split_first_chunk::<4>()?;
        let (ccs, witness) = rest.split_at_checked(u32::from_le_bytes(*len) as usize)?;
        Some(PackageCall { inputs: u16::from_le_bytes(*inputs).into(), ccs, witness })
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = (self.inputs as u16).to_le_bytes().to_vec();
        out.extend((self.ccs.len() as u32).to_le_bytes());
        out.extend_from_slice(self.ccs);
        out.extend_from_slice(self.witness);
        out
    }
}

/// The block the `assembly` target attaches to a package of state width `w`: one private input
/// `p`, the gate `p · p`, and the next state `z_0 + p · p` and then the rest of `z`. `None` above
/// a width of 64, whose block would be the target's own allocation, not the product's.
pub fn block(w: usize) -> Option<StepCircuit> {
    if w > 64 {
        return None;
    }
    let mut b = StepBuilder::new(Row, w, 1);
    let (z, p) = (b.input_state(), b.private_inputs()[0]);
    let g = b.square(p);
    let next: Vec<Affine> = z.iter().enumerate().map(|(i, &v)| if i == 0 { v + g } else { v.into() }).collect();
    b.finish(&next).ok()
}

/// The `PackageCall` bytes of a package on the lane cube that the `assembly` target's block
/// attaches to. It is a CCS of `2^12` rows and 64 columns, of state width 2, with a cell in its
/// rows 0 and 3, and a slot of 19 input columns, which hold `z_i` and `z_{i+1}` at width 2 after
/// `h_in`, `x`, the key, `i` and `z0`, after which the program adds 2 columns. Its row kind is the
/// block's, read from the block's own CCS.
fn state_package() -> Vec<u8> {
    let cell = |row, col| Cell { row, col, val: Fq::ONE };
    let block = block(2).expect("a block");
    let row = block.ccs().summary();
    let mut matrices = vec![Vec::new(); row.s() as usize];
    matrices[..3].clone_from_slice(&[vec![cell(0, 0)], vec![cell(0, 0)], vec![cell(3, 21)]]);
    let ccs = Ccs::unpadded(64 * 64, 64, matrices, row.terms().to_vec(), 2).expect("a CCS").to_bytes();
    let witness = le(&[19, 2, 0, 0, 1, 0, 1]);
    PackageCall { inputs: 19, ccs: &ccs, witness: &witness }.encode()
}

fn le(words: &[u64]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Seeds for `package`: Lean's loader rules on small programs, every expression tag, and a
/// Poseidon2 trace, each on a CCS on the lane cube of 64 rows a column.
fn package_seeds() -> Vec<(String, Vec<u8>)> {
    let terms = || vec![Term { coeff: Fq::ONE, mats: vec![0, 1] }, Term { coeff: -Fq::ONE, mats: vec![2] }];
    let empty = |cols: usize| Ccs::unpadded(64 * cols, cols, vec![vec![], vec![], vec![]], terms(), 0).expect("a CCS").to_bytes();
    // An expression of tag 1 is a form; a trace's input forms have no tag.
    let form = |col: u64| [1, 0, 1, col, 1];
    let mut tags = vec![17, 11, 0, 0, 7];
    tags.extend(form(0));
    tags.extend([2, 0, 3, 1, 0, 1, 1, 2]);
    tags.extend([3, 0, 3]);
    tags.extend(form(1));
    tags.extend([4]);
    tags.extend(form(2));
    tags.extend(form(3));
    tags.extend([5, 18446744073709551555]);
    tags.extend(form(4));
    tags.extend([6, 3, 0, 1, 0, 2]);
    tags.extend(form(5));
    tags.extend([7, 2, 0, 3, 1, 2, 0, 10]);
    tags.extend([7, 2, 0, 0, 1, 0, 0, 10]);
    tags.extend([8, 2, 1, 0, 7]);
    tags.extend(form(6));
    tags.extend([0, 3]);
    tags.extend([0, 5]);
    let mut trace = vec![25, 150, 1, 16];
    for col in 0..16 {
        trace.extend(&form(col)[1..]);
    }
    [
        ("empty", 0, empty(4), vec![]),
        ("tags", 17, empty(64), tags),
        ("trace", 16, empty(1024), [vec![16, 9, 0], [0, 1].repeat(9), trace].concat()),
    ]
    .into_iter()
    .map(|(name, inputs, ccs, program)| {
        let witness = le(&program);
        let call = PackageCall { inputs, ccs: &ccs, witness: &witness };
        assert!(Package::from_bytes(call.ccs, call.witness, call.inputs).is_ok(), "{name}: the seed loads");
        (name.to_owned(), call.encode())
    })
    .collect()
}

/// `final_proof`'s seed: `n`, then `vectors/ivc/final_v1.bin` up to its witness, which the target
/// completes from the vector. The completed proof is the vector's: it verifies for the run, and
/// the target's statement, from `z0` back to `z0`, stops it at the output hash.
fn final_proof_seed(fx: &IvcFixture) -> Vec<u8> {
    let prefix = &fx.final_proof[..fx.fold_len];
    let proof = fx.completed(prefix);
    let decoded = LaneFinalProof::from_bytes(&fx.key, fx.steps, &proof).expect("the seed decodes");
    assert_eq!(decoded.to_bytes(), &proof[..], "the seed round-trips");
    assert_eq!(verify_lane_ivc(&fx.key, fx.steps, &fx.z0, &fx.zn, Some(&proof)), Ok(()), "the completed seed verifies for the run");
    assert_eq!(verify_lane_ivc(&fx.key, fx.steps, &fx.z0, &fx.z0, Some(&proof)), Err(IvcReject::OutputHash), "and not from z0 back to z0");
    [&fx.steps.to_le_bytes()[..], prefix].concat()
}

/// `compressed_final_proof`'s seed: one run of the fixture's `n` steps, then
/// `vectors/compressed/final_v1.bin`, the compressed final proof of the same run, which verifies.
fn compressed_seed(fx: &IvcFixture) -> Vec<u8> {
    let proof = pinned_bin(&load_json("compressed/compressed_v1.json"), "compressed/final_v1.bin");
    let runs = [RunStatement { key: &fx.key, steps: fx.steps, z0: &fx.z0, zn: &fx.zn }];
    let decoded = CompressedFinalProof::from_bytes(&runs, &proof).expect("the seed decodes");
    assert_eq!(decoded.to_bytes(), proof, "the seed round-trips");
    assert_eq!(verify_lane_ivc_compressed(compression_key(), &runs, &proof), Ok(()), "the seed verifies");
    [&[1], &fx.steps.to_le_bytes()[..], &proof].concat()
}

/// The seed corpus: `(target, file name, bytes)`, every input a valid encoding.
pub fn seeds() -> Vec<(&'static str, String, Vec<u8>)> {
    let fx = fixture();
    let ivc = ivc_fixture();
    let key = &fx.key;
    let mut out = Vec::new();

    let run_keys = [(LANE_RUN, "bits_three_steps"), (LANE_RUN, "cube_two_steps"), (LANE_RUN, RUN_LABEL), (LANE_GOLDEN, "poseidon2_three_steps")].map(|(family, label)| (label, run_key(&run_case(family, label))));
    for (label, run_key) in run_keys.into_iter().chain([("v1", ivc.key.lane_key().clone())]) {
        assert_eq!(LaneKey::from_bytes(&run_key.to_bytes()).as_ref(), Ok(&run_key), "{label}: the key round-trips");
        out.push(("verifier_key", label.to_owned(), run_key.to_bytes()));
    }
    for (k, step) in fx.steps.iter().enumerate() {
        let (acc, cm, bundle) = (step.acc.to_bytes(), step.bundle.fresh().to_bytes(), step.bundle.to_bytes());
        assert_eq!(LaneAccumulator::from_bytes(key, &acc).as_ref(), Ok(&step.acc), "step {k}: the accumulator round-trips");
        assert_eq!(Commitment::from_bytes(key, &cm).as_ref(), Ok(step.bundle.fresh()), "step {k}: the commitment round-trips");
        assert_eq!(LaneBundle::from_bytes(key, &bundle).as_ref(), Ok(&step.bundle), "step {k}: the bundle round-trips");
        out.extend([("accumulator", format!("step{k}"), acc), ("commitment", format!("step{k}"), cm), ("step_bundle", format!("step{k}"), bundle)]);
    }
    out.push(("accumulator", "final".to_owned(), fx.final_acc.to_bytes()));

    out.extend(package_seeds().into_iter().map(|(name, bytes)| ("package", name, bytes)));
    out.extend(package_seeds().into_iter().chain([("state".to_owned(), state_package())]).map(|(name, bytes)| ("assembly", name, bytes)));
    out.push(("final_proof", "final_v1".to_owned(), final_proof_seed(ivc)));
    out.push(("compressed_final_proof", "final_v1".to_owned(), compressed_seed(ivc)));
    out
}

fn run_case(family: &str, label: &str) -> Case {
    load_in(family, "run.json").cases.into_iter().find(|c| c.str("label") == label).unwrap_or_else(|| panic!("{family}: no run {label}"))
}

fn text<'a>(v: &'a Value, key: &str) -> &'a str {
    v[key].as_str().unwrap_or_else(|| panic!("`{key}` is not a string"))
}

fn hex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex")).collect()
}

fn seed(vector: &Value) -> [u8; 32] {
    hex(text(vector, "seed")).try_into().expect("a 32-byte seed")
}

/// A vector's binary file, `rel`, after checking it against the SHA-256 its pinned JSON holds.
fn pinned_bin(vector: &Value, rel: &str) -> Vec<u8> {
    let bytes = std::fs::read(vectors_dir().join(rel)).unwrap_or_else(|e| panic!("{rel}: {e}"));
    assert_eq!(sha256_hex(&bytes), text(vector, "final_sha256"), "{rel} is the one its JSON pins");
    bytes
}

fn fq(v: u64) -> Fq {
    Fq::from_canonical(v).expect("vector inputs are canonical")
}

fn fqs(case: &Case, key: &str) -> Vec<Fq> {
    case.words(key).into_iter().map(fq).collect()
}

fn rqs(case: &Case, key: &str) -> Vec<Rq> {
    case.rings(key).into_iter().map(|w| Rq::from_coeffs(w.map(fq))).collect()
}

fn rq(case: &Case, key: &str) -> Rq {
    Rq::from_coeffs(case.ring(key).map(fq))
}

fn e(case: &Case, key: &str) -> E {
    let [re, im] = case.e(key);
    E { re: fq(re), im: fq(im) }
}

fn es(case: &Case, key: &str) -> Vec<E> {
    case.es(key).into_iter().map(|[re, im]| E { re: fq(re), im: fq(im) }).collect()
}

/// A lane case's application at its own sizes, its rows the lane cube's.
fn ccs(case: &Case) -> Ccs {
    let app = case.app("app");
    let matrices = app.matrices.iter().map(|m| m.iter().map(|c| Cell { row: c.row, col: c.col, val: fq(c.val) }).collect()).collect();
    let terms = app.terms.iter().map(|t| Term { coeff: fq(t.coeff), mats: t.mats.clone() }).collect();
    Ccs::unpadded(app.rows, app.cols, matrices, terms, app.w).expect("a valid application")
}

fn profile(case: &Case) -> Profile {
    Profile::V1.with_kappa(case.u64("kappa") as u32).with_max_folds(case.u64("L") as u32).with_nc_b(case.u64("b") as u32)
}

/// A run's verifier key on the lane cube, from its application's summary, its profile and its pp.
fn run_key(case: &Case) -> LaneKey {
    let w = case.words("pp");
    let pp = PpDigest::from_words([fq(w[0]), fq(w[1]), fq(w[2]), fq(w[3])]);
    LaneKey::new(ccs(case).summary().clone(), &profile(case), pp).expect("a valid key")
}

fn accumulator(key: &LaneKey, index: u32, acc: &Case) -> LaneAccumulator {
    let k = acc.e_lists("K").into_iter().map(|v| core::array::from_fn(|t| E { re: fq(v[t][0]), im: fq(v[t][1]) })).collect();
    let generators = LaneGenerators::new(es(acc, "lam"), e(acc, "mu0"), k);
    let inst = LaneAccInstance::new(rqs(acc, "cm"), es(acc, "r"), generators, rqs(acc, "Y"), rqs(acc, "beta"), rq(acc, "e"), rq(acc, "u"));
    LaneAccumulator::new(key, index, inst).expect("the shape's sizes")
}
