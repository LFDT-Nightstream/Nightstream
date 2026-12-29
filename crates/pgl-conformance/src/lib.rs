//! # Backend conformance: every vector that exercises a kernel, through the public API
//!
//! A GPU crate dev-depends on this and calls `all(&its_backend)`. Every kernel runs here: the
//! commitment, the merged sum-check, the claims and the next witness in the `*_run_json`
//! functions, and the opening, claims and norm in the `*_decide_reject_json` ones, on v1's step,
//! DR-030's on the lane cube (`lane_run/`, `lane_golden/`). They are compared with the vectors'
//! bytes, not with the CPU backend, so a backend that passes is byte-exact with Lean. Only the
//! public API is used, so this file is also the proof that a consumer can drive the step prover,
//! the step verifier and the final check from the outside. The verifier alone, which runs no
//! kernel, takes `lane_fs/` from public data ([`lane_fs_step_json`], [`lane_fs_step_reject_json`]).

use std::vec::Vec;

use pgl_testvec::{Case, GOLDEN_CIRCUIT, LANE_FS, LANE_GOLDEN, LANE_RUN, load, load_in};
use protogalattice::backend::Backend;
use protogalattice::{
    Assignment, Ccs, Cell, Commitment, E, Fq, KeySpec, LaneAccInstance, LaneAccumulator, LaneBundle, LaneGenerators, LaneKey, LaneRunState, LaneSetup, Layout, PpDigest,
    Profile, Reject, Rq, Term, Witness, decide_lane, prove_lane, verify_lane,
};

/// Run every family.
pub fn all(backend: &dyn Backend) {
    lane_run_json(backend);
    lane_run_decide_reject_json(backend);
    lane_golden_run_json(backend);
    lane_golden_decide_reject_json(backend);
}

fn fq(v: u64) -> Fq {
    Fq::from_canonical(v).expect("vector inputs are canonical")
}

/// A case's word list as field elements (`inputs`, `outputs`, `fresh_z`).
pub fn fqs(case: &Case, key: &str) -> Vec<Fq> {
    case.words(key).into_iter().map(fq).collect()
}

fn rqs(case: &Case, key: &str) -> Vec<Rq> {
    case.rings(key).into_iter().map(|w| Rq::from_coeffs(w.map(fq))).collect()
}

fn rq(case: &Case, key: &str) -> Rq {
    Rq::from_coeffs(case.ring(key).map(fq))
}

fn es(case: &Case, key: &str) -> Vec<E> {
    case.es(key).into_iter().map(|[re, im]| E { re: fq(re), im: fq(im) }).collect()
}

fn pp(case: &Case) -> PpDigest {
    let w = case.words("pp");
    PpDigest::from_words([fq(w[0]), fq(w[1]), fq(w[2]), fq(w[3])])
}

/// A case's application, under the key `app`, padded to a square: golden's circuit at its own
/// sizes, whose words the pp digest reads.
pub fn ccs_of(case: &Case) -> Ccs {
    let app = case.app("app");
    let matrices = app.matrices.iter().map(|m| m.iter().map(|c| Cell { row: c.row, col: c.col, val: fq(c.val) }).collect()).collect();
    let terms = app.terms.iter().map(|t| Term { coeff: fq(t.coeff), mats: t.mats.clone() }).collect();
    Ccs::new(app.rows, app.cols, matrices, terms, app.w).expect("a valid application")
}

/// A run case's profile: `kappa`, `L` and `b`.
pub fn profile_of(case: &Case) -> Profile {
    Profile::V1.with_kappa(case.u64("kappa") as u32).with_max_folds(case.u64("L") as u32).with_nc_b(case.u64("b") as u32)
}

/// `encodeVec`, the canonical witness export's own format.
fn encode(w: &[Rq]) -> Vec<u8> {
    w.iter().flat_map(|r| r.coeffs().iter().flat_map(|c| c.get().to_le_bytes())).collect()
}

fn e(case: &Case, key: &str) -> E {
    let [re, im] = case.e(key);
    E { re: fq(re), im: fq(im) }
}

/// A lane case's application at its own sizes, its rows the lane cube's (`app`).
pub fn lane_ccs_of(case: &Case) -> Ccs {
    let app = case.app("app");
    let matrices = app.matrices.iter().map(|m| m.iter().map(|c| Cell { row: c.row, col: c.col, val: fq(c.val) }).collect()).collect();
    let terms = app.terms.iter().map(|t| Term { coeff: fq(t.coeff), mats: t.mats.clone() }).collect();
    Ccs::unpadded(app.rows, app.cols, matrices, terms, app.w).expect("a valid application")
}

/// A lane case's layout on its `m` elements.
pub fn layout_of(case: &Case) -> Layout {
    Layout::new(case.u64("m") as usize, &case.layout("layout")).expect("a valid layout")
}

/// A lane accumulator instance `(cm, r, λ⃗, μ_0, K, Ŷ, β, e, u)`.
pub fn lane_instance(acc: &Case) -> LaneAccInstance {
    let k = acc.e_lists("K").into_iter().map(|v| core::array::from_fn(|t| E { re: fq(v[t][0]), im: fq(v[t][1]) })).collect();
    let generators = LaneGenerators::new(es(acc, "lam"), e(acc, "mu0"), k);
    LaneAccInstance::new(rqs(acc, "cm"), es(acc, "r"), generators, rqs(acc, "Y"), rqs(acc, "beta"), rq(acc, "e"), rq(acc, "u"))
}

/// A lane run case's setup on its layout: its key given with its pp, or derived from its seed
/// (DR-011). A seeded run's pp is DR-011's digest of its application at its own sizes, before the
/// rows are padded to the lanes, golden's 256 rows, and of its layout's words, the span layout
/// with every column a field value on 41 lanes in column order (`pp_laneFprimeIVC`), which
/// `PpDigest::derive_lane` gives from the CCS, the layout and the seed alone.
pub fn lane_setup_of(case: &Case) -> LaneSetup {
    let (mut layout, profile) = (layout_of(case), profile_of(case));
    let setup = if case.has("seed") {
        let seed: [u8; 32] = case.hex("seed").try_into().expect("a 32-byte seed");
        let golden = ccs_of(&load(GOLDEN_CIRCUIT).cases[0]);
        assert_eq!(golden.matrices(), lane_ccs_of(case).matrices(), "golden's cells");
        let spans = Layout::from_spans(layout.columns(), layout.m(), 41, layout.columns(), &[]).expect("the golden run's layout");
        assert!((0..layout.columns()).all(|c| spans.span(c).eq(layout.span(c))), "the golden run's layout, span for span");
        layout = spans;
        assert_eq!(PpDigest::derive_lane(&golden, &layout, &profile, &seed), Ok(pp(case)), "the pp digest from the seed");
        LaneSetup::new(golden, layout, profile, KeySpec::Seed(seed))
    } else {
        LaneSetup::new(lane_ccs_of(case), layout, profile, KeySpec::Explicit { rows: rqs(case, "key"), pp: pp(case) })
    }
    .expect("a valid setup");
    assert_eq!(setup.verifier_key().pp(), pp(case), "the pp digest");
    setup
}

/// One honest run through `prove_lane`, step by step: the accumulator and its digest, the bundle's
/// output state, commitment and proof Lean's byte for byte, the next accumulator and witness, and
/// the verifier on each bundle, under a key built from the application's summary, the profile and
/// the pp digest alone, agrees with the prover's next accumulator; then the last accumulator and
/// witness, a state resumed from its export, the bound after the run's folds and the final check
/// through the backend.
///
/// A run whose application has a state width `w > 0` states each step's `inputs` and `outputs`
/// (DR-014): the bundle carries the step's outputs, and the verifier takes the inputs from the
/// caller, never from the same bundle.
fn lane_honest_run(backend: &dyn Backend, case: &Case) {
    let label = case.str("label");
    let setup = lane_setup_of(case);
    let key = LaneKey::new(lane_ccs_of(case).summary().clone(), &profile_of(case), pp(case)).expect("a valid key");
    assert_eq!(&key, setup.verifier_key(), "{label}: the light client's key");
    let mut state = LaneRunState::initial(&setup, backend).expect("the backend takes the run");
    for (k, step) in case.list("steps").iter().enumerate() {
        let before = state.accumulator().clone();
        assert_eq!(before.instance(), &lane_instance(&step.sub("acc")), "{label} step {k}: acc");
        assert_eq!(before.digest().iter().map(|x| x.get()).collect::<Vec<_>>(), step.words("acc_digest"), "{label} step {k}: acc_digest");
        let (input, outputs) = if step.has("inputs") { (fqs(step, "inputs"), fqs(step, "outputs")) } else { (Vec::new(), Vec::new()) };

        let bundle = prove_lane(&setup, backend, &mut state, Assignment::new(fqs(step, "fresh_z"))).expect("an honest step proves");
        assert_eq!(bundle.output_state(), &outputs[..], "{label} step {k}: outputs");
        assert_eq!(bundle.fresh().elements(), &rqs(step, "fresh_cm")[..], "{label} step {k}: fresh_cm");
        assert_eq!(bundle.proof().len() as u64, step.u64("proof_len"));
        assert_eq!(bundle.proof(), &step.hex("proof")[..], "{label} step {k}: proof");

        let next = state.accumulator();
        assert_eq!(next.index() as u64, step.u64("next_index"));
        assert_eq!(next.instance(), &lane_instance(&step.sub("next_acc")), "{label} step {k}: next_acc");
        assert_eq!(state.export_witness().unwrap(), encode(&rqs(step, "next_w")), "{label} step {k}: next_w");
        assert_eq!(&verify_lane(&key, &before, &input, &bundle).expect("the verifier accepts"), next, "{label} step {k}: verify");
    }
    assert_eq!(state.accumulator().instance(), &lane_instance(&case.sub("final_acc")));
    let final_w = rqs(case, "final_w");
    let exported = state.export_witness().unwrap();
    assert_eq!(exported, encode(&final_w));
    let w = Witness::from_bytes(&exported, final_w.len()).expect("an export decodes");
    let resumed = LaneRunState::resume(&setup, backend, state.accumulator().clone(), w).expect("the backend takes the state");
    assert_eq!(resumed.export_witness().unwrap(), exported, "{label}: a state resumed from its export");
    assert_eq!(key.shape().norm_bound(state.accumulator().index()), case.u64("bound"), "{label}: bound");
    assert_eq!(decide_lane(&setup, backend, &state, case.u64("bound")).unwrap(), case.bool("accept"), "{label}: decide");
}

/// A decide-reject case on the lane cube: the named run's setup, the case's accumulator and
/// witness, `decide_lane` false.
fn lane_decide_reject(backend: &dyn Backend, runs: &[Case], case: &Case) {
    let run = runs.iter().find(|r| r.str("label") == case.str("run")).expect("the named run");
    let setup = lane_setup_of(run);
    let acc = LaneAccumulator::new(setup.verifier_key(), 0, lane_instance(&case.sub("acc"))).expect("the shape's sizes");
    let state = LaneRunState::resume(&setup, backend, acc, Witness::new(rqs(case, "w"))).expect("the backend takes the state");
    assert_eq!(decide_lane(&setup, backend, &state, case.u64("bound")).unwrap(), case.bool("accept"), "{}", case.str("label"));
    assert!(!case.bool("accept"));
}

/// The lane run family's `run.json`: `bits_three_steps`, `state_three_steps`, with a state, and
/// `cube_two_steps`, each with its key given.
pub fn lane_run_json(backend: &dyn Backend) {
    for case in &load_in(LANE_RUN, "run.json").cases {
        lane_honest_run(backend, case);
    }
}

/// The lane run family's `decide_reject.json`: eleven rejects, each making `decide_lane` false.
pub fn lane_run_decide_reject_json(backend: &dyn Backend) {
    let runs = load_in(LANE_RUN, "run.json").cases;
    for case in &load_in(LANE_RUN, "decide_reject.json").cases {
        lane_decide_reject(backend, &runs, case);
    }
}

/// The golden run: a chain of three Poseidon2 permutations at state width 16 and κ = 17, its 256
/// rows padded to the lanes of 256 ring elements, each column a field value on 41 lanes, with the key
/// from the seed (DR-011, derived on demand inside the commit kernel), pp from the setup, bound
/// 384.
pub fn lane_golden_run_json(backend: &dyn Backend) {
    for case in &load_in(LANE_GOLDEN, "run.json").cases {
        lane_honest_run(backend, case);
    }
}

/// The golden run's `decide_reject.json` on the lane cube: eleven rejects.
pub fn lane_golden_decide_reject_json(backend: &dyn Backend) {
    let runs = load_in(LANE_GOLDEN, "run.json").cases;
    for case in &load_in(LANE_GOLDEN, "decide_reject.json").cases {
        lane_decide_reject(backend, &runs, case);
    }
}

/// A `lane_fs/` step case from public data: the key from its application's summary, profile and
/// pp, its accumulator at its index, its input state and its bundle.
fn lane_statement(case: &Case) -> (LaneKey, LaneAccumulator, Vec<Fq>, LaneBundle) {
    let st = case.sub("statement");
    let key = LaneKey::new(lane_ccs_of(case).summary().clone(), &profile_of(case), pp(&st)).expect("a valid key");
    let acc = LaneAccumulator::new(&key, st.u64("index") as u32, lane_instance(&st.sub("acc"))).expect("the shape's sizes");
    let fresh = Commitment::new(&key, rqs(&st, "fresh")).expect("κ ring elements");
    let state = if st.has("state") { fqs(&st, "state") } else { Vec::new() };
    let (input, output) = state.split_at(key.shape().state_width());
    (key, acc, input.to_vec(), LaneBundle::new(output.to_vec(), fresh, case.hex("proof")))
}

/// `lane_fs/step.json` through `verify_lane` from public data: every case accepted, with Lean's
/// accumulator digest, proof length, output index and output accumulator.
pub fn lane_fs_step_json() {
    for case in &load_in(LANE_FS, "step.json").cases {
        let label = case.str("label");
        let (key, acc, input, bundle) = lane_statement(case);
        assert_eq!(acc.digest().iter().map(|x| x.get()).collect::<Vec<_>>(), case.words("acc_digest"), "{label}: acc_digest");
        assert_eq!(key.proof_len() as u64, case.u64("proof_len"), "{label}");
        let out = verify_lane(&key, &acc, &input, &bundle).expect("the vectors' proofs verify");
        assert!(case.bool("accept"));
        assert_eq!((out.index() as u64, out.instance()), (case.u64("output_index"), &lane_instance(&case.sub("output"))), "{label}");
    }
}

/// `lane_fs/step_reject.json` through `verify_lane` from public data: every case refused for
/// Lean's reason.
pub fn lane_fs_step_reject_json() {
    for case in &load_in(LANE_FS, "step_reject.json").cases {
        let label = case.str("label");
        let (key, acc, input, bundle) = lane_statement(case);
        assert!(!case.bool("accept"));
        let got = verify_lane(&key, &acc, &input, &bundle);
        match case.str("reason") {
            "index_at_cap" => assert_eq!(got, Err(Reject::IndexAtCap), "{label}"),
            "length" => assert_eq!(got, Err(Reject::ProofLength), "{label}"),
            "non_canonical" => assert!(matches!(got, Err(Reject::NonCanonicalWord { .. })), "{label}: {got:?}"),
            "final_check" => assert_eq!(got, Err(Reject::FinalCheck), "{label}"),
            other => panic!("unknown reject reason {other} in {label}"),
        }
    }
}
