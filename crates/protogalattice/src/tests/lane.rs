//! `lane_fs/`, `lane_run/` and `lane_golden/poseidon2/`: DR-030's step on the lane cube against
//! Lean's vectors (`Implementation/Export/Vectors/LaneFsVectors.lean`, `Implementation/Export/Vectors/LaneRunVectors.lean`, `Implementation/Export/Vectors/LaneGoldenVectors.lean`).
//!
//! The schedules, recorded at the lane shape, give every tag byte for byte, and each duplex case of
//! `transcript.json` is its step's transcript. The verifier accepts each step of `step.json`, and
//! `F_changed` and `Y_coefficient_changed`, with Lean's sizes, tags, digest, challenges and output,
//! and rejects each case of `step_reject.json` for Lean's reason, with Lean's three checks, its two
//! weakened ones and `only_check`. Each step's witness decodes to its assignment through the
//! layout, and its column values' constant terms are the assignment. The prover gives every proof
//! of `step.json` byte for byte from its statement, `z`, `acc_w` and `F`. Every run, golden's
//! included, proves through `prove_lane` step by step from the starting state, each bundle Lean's
//! byte for byte, to Lean's last state, whose final check accepts through the backend and on the
//! public witness, and the final check rejects each case of both `decide_reject.json` files on its
//! clauses, on public data and through the backend. The lane bytes round-trip and are exact. A
//! layout of every shape a span takes proves, and its claims by element are the claims by column.
//! Two ignored tests time a step at v1's size.

use std::string::String;
use std::vec;
use std::vec::Vec;

use pgl_arith::{Challenge, D, Fq, Q, Rq, codec};
use pgl_hash::pattern::{frames, tag};
use pgl_hash::{Duplex, PatternOp, Sample, SampleKind, Tag};
use pgl_testvec::{Case, GOLDEN_CIRCUIT, LANE_FS, LANE_GOLDEN, LANE_RUN, load, load_in};

use super::{ccs_of, e, es, fq, fqs, lane_acc_of, lane_ccs_of, pp_of, profile_of, rqs};
use crate::folding::transcript::bundle::{Commitment, Reject};
use crate::circuit::ccs::{Ccs, CcsSummary, Cell, row};
use crate::support::backend::{self, Assignment, BackendError, Cpu, Reason, Secret, SecretVec, Witness};
use crate::folding::{
    LaneAccInstance, LaneAccumulator, LaneBundle, LaneKey, LaneRunState, LaneSetup, Layout, LayoutError, Span, Readings, StackTags, StackTrace, T, check_and_fold, checks, claims,
    column_value, decide_lane, ell2, encode, equation, lane_decide, linear, pattern_of, prove_lane, prove_on, reading_count, record_acc, record_step, secret_claims, stack,
    transcript, verify_lane, verify_traced,
};
use crate::support::prover::ProveError;
use crate::folding::transcript::rounds::StatementInput;
use crate::folding::transcript::rounds::{ACC_DOMAIN, STEP_DOMAIN};
use crate::support::commitment::{KeySpec, PpDigest, SetupError, commit};
use crate::circuit::ccs::shape::{Profile, ShapeError, StepShape};
use crate::support::wire::{FormatError, Reader};

/// The accepted cases that change one part of `cube_folded`'s proof, which the step does not read.
const ALTERED: [&str; 2] = ["F_changed", "Y_coefficient_changed"];

/// The run families: `lane_run/` and the golden run.
const RUNS: [&str; 2] = [LANE_RUN, LANE_GOLDEN];

/// The row `a·b + s^7 = c` on the lane cube: `2^ℓ₁` elements, so `2^(6+ℓ₁)` rows, `2^ℓz`
/// columns, `s = 4`, no public state, at κ.
fn row_shape(ell1: usize, ellz: usize, kappa: u32) -> StepShape {
    let summary = CcsSummary::unpadded(1 << (6 + ell1), 1 << ellz, vec![Vec::new(); row::MATRICES], row::terms(), 0).unwrap();
    StepShape::new(&summary, &Profile::V1.with_kappa(kappa)).unwrap()
}

/// The tags' v1 shape, `Params.v1`'s: `2^19` elements and columns, κ = 17.
fn v1_shape() -> StepShape {
    row_shape(19, 19, 17)
}

fn words(xs: &[Fq]) -> Vec<u64> {
    xs.iter().map(|x| x.get()).collect()
}

/// A case's layout on its `m` elements.
fn layout_of(case: &Case) -> Layout {
    Layout::new(case.u64("m") as usize, &case.layout("layout")).expect("the vectors' layouts are valid")
}

/// The golden run's layout on `m` elements: the span layout with every column before 256 on the
/// element of its number and no spans (`Export.LaneGolden.lay`), whose words `pgl/pp` absorbs.
pub(super) fn golden_layout(m: usize) -> Layout {
    Layout::from_spans(256, m, 41, 256, &[]).expect("the golden run's layout")
}

/// A layout's lanes, column by column.
fn lanes(layout: &Layout) -> Vec<Vec<(usize, usize)>> {
    (0..layout.columns()).map(|c| layout.span(c).collect()).collect()
}

/// `a` with `e` in place of its `e`.
fn with_e(a: &LaneAccInstance, e: Rq) -> LaneAccInstance {
    LaneAccInstance::new(a.cm().to_vec(), a.r().to_vec(), a.generators().clone(), a.y().to_vec(), a.beta().to_vec(), e, *a.u())
}

/// A step case's key, accumulator, input state and bundle.
fn statement(case: &Case) -> (LaneKey, LaneAccumulator, Vec<Fq>, LaneBundle) {
    let st = case.sub("statement");
    let key = LaneKey::new(lane_ccs_of(case).summary().clone(), &profile_of(case), pp_of(&st)).unwrap();
    let acc = LaneAccumulator::new(&key, st.u64("index") as u32, lane_acc_of(&st.sub("acc"))).unwrap();
    let fresh = Commitment::new(&key, rqs(&st, "fresh")).unwrap();
    let state = if st.has("state") { fqs(&st, "state") } else { Vec::new() };
    let (input, output) = state.split_at(key.shape().state_width());
    (key, acc, input.to_vec(), LaneBundle::new(output.to_vec(), fresh, case.hex("proof")))
}

fn with_proof(bundle: &LaneBundle, proof: Vec<u8>) -> LaneBundle {
    LaneBundle::new(bundle.output_state().to_vec(), bundle.fresh().clone(), proof)
}

/// The sizes a case states, its parameter words, and Lean's closed form of the proof's length at
/// `kl = kh = k`, `16 (ℓ₀ + ℓ₁) k + 32 J + (2ν + t) · 512`, against the recorded one.
fn sizes(case: &Case, key: &LaneKey) {
    let (label, shape, u) = (case.str("label"), key.shape(), |k: &str| case.u64(k) as usize);
    assert_eq!((shape.kh(), reading_count(shape), ell2(shape), T, shape.m()), (u("k"), u("reads"), u("ell2"), u("t"), u("m")), "{label}");
    assert_eq!((shape.ell0(), shape.ell1(), shape.ellz(), shape.degree(), shape.s(), shape.b(), shape.kappa()), (u("ell0"), u("ell1"), u("ellz"), u("deg"), u("s"), u("b"), u("kappa")), "{label}");
    assert_eq!(shape.max_folds() as usize, u("L"), "{label}");
    assert_eq!(shape.param_words().to_vec(), case.words("params"), "{label}: DR-015's words, at m = 2^ℓ₁");
    let closed = 16 * shape.ell() * shape.kh() + 32 * reading_count(shape) + (2 * 2 + T) * 512;
    assert_eq!(key.proof_len(), closed, "{label}");
}

/// The row has degree 7, so `kh = 8` at `b = 1` and at `b = 2`, and the two shapes record the same
/// pattern. Their tags differ by DR-007's word `B = b − 1` alone (`Params.words`).
#[test]
fn tags_bind_the_range_parameter() {
    let at = |b: u32| {
        let summary = CcsSummary::unpadded(1 << 7, 1 << 1, vec![Vec::new(); row::MATRICES], row::terms(), 0).unwrap();
        StepShape::new(&summary, &Profile::V1.with_nc_b(b)).unwrap()
    };
    let (narrow, v1) = (at(1), at(2));
    assert_eq!(narrow.kh(), v1.kh());
    for protocol in [crate::LaneProtocol::V1, crate::LaneProtocol::CompactV2] {
        let (narrow, v1) = (StackTags::record(&narrow, protocol), StackTags::record(&v1, protocol));
        assert_ne!(narrow.step(), v1.step(), "{protocol:?}");
        assert_ne!(narrow.acc(), v1.acc(), "{protocol:?}");
    }
}

/// A step case's stated step and accumulator tags.
fn case_tags(case: &Case, key: &LaneKey) {
    let (step, acc) = (fqs(case, "step_tag"), fqs(case, "acc_tag"));
    assert_eq!((key.tags().step(), key.tags().acc()), (Tag([step[0], step[1]]), Tag([acc[0], acc[1]])), "{}", case.str("label"));
}

/// Every challenge a case records, against the verifier's.
fn challenges(ch: &Case, tr: &StackTrace, label: &str) {
    assert_eq!((&tr.alpha, &tr.beta_lo, tr.gamma), (&es(ch, "alpha"), &es(ch, "beta_lo"), e(ch, "gamma")), "{label}");
    assert_eq!((&tr.rho, &tr.lambda), (&es(ch, "r"), &es(ch, "lam")), "{label}");
    let c = |x: &Challenge| x.ring().centred();
    assert_eq!([c(&tr.sigma), c(&tr.delta), c(&tr.alpha_f), c(&tr.c)], [ch.challenge("sigma"), ch.challenge("delta"), ch.challenge("alpha_fold"), ch.challenge("c")], "{label}");
}

/// A setup with the zero key, for a step case: `lane_fs/` has no key, and its checks never commit.
fn zero_key_setup(case: &Case, key: &LaneKey) -> LaneSetup {
    let rows = vec![Rq::ZERO; key.shape().kappa() * key.shape().m()];
    LaneSetup::new(lane_ccs_of(case), layout_of(case), profile_of(case), KeySpec::Explicit { rows, pp: key.pp() }).unwrap()
}

/// A run case's setup: its key given with its pp, or derived from its seed (DR-011), with its pp
/// computed from the application at its own sizes, golden's 256 rows (`pp_laneFprimeIVC`'s
/// digest), whose rows the setup pads to the lanes.
fn setup_of(run: &Case) -> LaneSetup {
    if run.has("seed") {
        let golden = ccs_of(&load(GOLDEN_CIRCUIT).cases[0]);
        assert_eq!(golden.matrices(), lane_ccs_of(run).matrices(), "golden's cells");
        let layout = golden_layout(run.u64("m") as usize);
        assert_eq!(lanes(&layout), lanes(&layout_of(run)), "the golden run's layout, span for span");
        let setup = LaneSetup::new(golden, layout, profile_of(run), KeySpec::Seed(run.hex("seed").try_into().unwrap())).unwrap();
        assert_eq!(setup.verifier_key().pp(), pp_of(run), "the seeded setup's pp");
        assert_eq!(setup.verifier_key().summary(), lane_ccs_of(run).summary(), "the rows padded to the lanes");
        return setup;
    }
    LaneSetup::new(lane_ccs_of(run), layout_of(run), profile_of(run), KeySpec::Explicit { rows: rqs(run, "key"), pp: pp_of(run) }).unwrap()
}

/// The final check's three clauses on a public witness: the opening, the equation over the two
/// stacked rows at the carried point, with the claims on one thread, and the norm.
fn clauses(setup: &LaneSetup, acc: &LaneAccInstance, w: &[Rq], bound: u64) -> [bool; 3] {
    let opening = commit(setup.key(), |j| w[j]) == acc.cm();
    let equation = equation(acc, &claims(setup, acc.u(), |j| w[j], acc.r(), 1)) == *acc.e();
    [opening, equation, w.iter().all(|x| x.inf_norm() <= bound)]
}

#[test]
fn compact_lane_matches_lean() {
    use crate::LaneProtocol;
    let vector = Case(pgl_testvec::load_json("lane_fs/compact_v2.json"));
    let cases = load_in(LANE_FS, "step.json").cases;
    let case = cases.iter().find(|c| c.str("label") == vector.str("fixture")).unwrap();
    let (v1, _, input, original) = statement(case);
    let key = LaneKey::new_for_protocol(v1.summary().clone(), &profile_of(case), v1.pp(), LaneProtocol::CompactV2).unwrap();
    assert_eq!(words(&key.tags().acc().0), vector.words("tag"));
    let mut acc = LaneAccumulator::initial(&key);
    for step in vector.list("steps") {
        assert_eq!(words(acc.digest()), step.words("input_digest"));
        let bundle = LaneBundle::for_protocol(key.protocol(), original.output_state().to_vec(), original.fresh().clone(), step.hex("proof"));
        acc = verify_lane(&key, &acc, &input, &bundle).unwrap();
        assert_eq!(words(acc.digest()), step.words("output_digest"));
        assert_eq!(*acc.instance().e(), super::rq(step.ring("c0")));
    }
}

#[test]
fn compact_lane_folds_bind_the_equation() {
    use crate::LaneProtocol;
    for case in load_in(LANE_RUN, "run.json").cases {
        let full = setup_of(&case);
        let setup = LaneSetup::new_for_protocol(lane_ccs_of(&case), layout_of(&case), profile_of(&case),
            KeySpec::Explicit { rows: rqs(&case, "key"), pp: pp_of(&case) }, LaneProtocol::CompactV2).unwrap();
        let key = setup.verifier_key();
        let cpu = Cpu::default();
        let mut prover = LaneRunState::initial(&setup, &cpu).unwrap();
        let mut verifier = LaneAccumulator::initial(key);
        let old = LaneAccumulator::initial(full.verifier_key());
        assert_eq!(verifier.to_bytes().len() + 2 * codec::RQ_BYTES, old.to_bytes().len());
        assert_ne!(old.digest(), verifier.digest());
        assert!(LaneAccumulator::from_bytes(full.verifier_key(), &verifier.to_bytes()).is_err());
        assert!(LaneAccumulator::from_bytes(key, &old.to_bytes()).is_err());
        assert_eq!(LaneKey::from_protocol_bytes(LaneProtocol::CompactV2, &key.to_bytes()).unwrap(), *key);
        assert!(LaneKey::from_bytes(&key.to_bytes()).is_err());

        for step in case.list("steps") {
            let input = if step.has("inputs") { fqs(&step, "inputs") } else { Vec::new() };
            let bundle = prove_lane(&setup, &cpu, &mut prover, Assignment::new(fqs(&step, "fresh_z"))).unwrap();
            let bundle = LaneBundle::from_bytes(key, &bundle.to_bytes()).unwrap();
            verifier = verify_lane(key, &verifier, &input, &bundle).unwrap();
            assert_eq!(prover.accumulator(), &verifier);
            let mut bytes = verifier.to_bytes();
            assert_eq!(LaneAccumulator::from_bytes(key, &bytes).unwrap(), verifier);
            let c0 = bytes.len() - 2 * codec::RQ_BYTES;
            bytes[c0] ^= 1;
            let changed = LaneAccumulator::from_bytes(key, &bytes).unwrap();
            let w = prover.witness().download().unwrap().declassify(Reason::Export);
            let bound = key.shape().norm_bound(verifier.index());
            assert!(lane_decide(&setup, verifier.instance(), &w, bound));
            assert!(!lane_decide(&setup, changed.instance(), &w, bound));
        }
    }
}

/// The run's witness, read from the backend.
fn witness(state: &LaneRunState) -> Vec<Rq> {
    state.witness().download().unwrap().declassify(Reason::Export)
}

/// The equation of `a` holds at the witness `w`.
fn holds(setup: &LaneSetup, a: &LaneAccInstance, w: &[Rq]) -> bool {
    equation(a, &claims(setup, a.u(), |j| w[j], a.r(), 3)) == *a.e()
}

/// A fresh witness and its assignment: the coefficients are ternary, the layout decodes the
/// witness to the assignment, and each column's value has the assignment's entry as its constant
/// term (`colDigC_eq`).
fn decodes(layout: &Layout, w: &[Rq], z: &[Fq], label: &str) {
    assert!(w.iter().all(|x| x.inf_norm() <= 1), "{label}: ternary");
    assert_eq!(layout.decode(w), z, "{label}: z = G · cf(w)");
    for (c, &zc) in z.iter().enumerate() {
        assert_eq!(column_value(layout, c, &Rq::ONE, |k| w[k]).coeff(0), zc, "{label}: column {c}");
    }
}

/// The parts of a step's proof that are not the honest prover's (`laneHonestClaimsC`), of `v_1`,
/// `v_0`, `Ŷ_1`, `Ŷ_0` and `F`: the honest values are the readings at the output's generators
/// `(ρ_lo, μ_0', K')` of the claims of `(1, w)` and `(u, acc_w)` at `ρ`, its claims their stacks
/// under `G(λ⃗)`, and its `F` zero.
fn dishonest(setup: &LaneSetup, acc: &LaneAccInstance, acc_w: &[Rq], w: &[Rq], out: &LaneAccInstance, tr: &StackTrace) -> Vec<&'static str> {
    let g = out.generators();
    let readings = Readings::new(&tr.rho[..pgl_arith::LOG_SLOTS], g.mu0(), g.k());
    let (x1, x0) = (claims(setup, &Rq::ONE, |j| w[j], &tr.rho, 1), claims(setup, acc.u(), |j| acc_w[j], &tr.rho, 1));
    let multipliers = readings.multipliers(&tr.lambda);
    let parts = [
        ("v1", readings.read(&x1) == tr.fresh_values()),
        ("v0", readings.read(&x0) == tr.acc_values()),
        ("Y1", stack(&multipliers, &x1)[..] == *tr.fresh_claim()),
        ("Y0", stack(&multipliers, &x0)[..] == *tr.acc_claim()),
        ("F", tr.f == [Rq::ZERO; T]),
    ];
    parts.into_iter().filter(|(_, honest)| !honest).map(|(part, _)| part).collect()
}

fn sample_kind(sample: u64) -> SampleKind {
    match sample {
        1 => SampleKind::C,
        2 => SampleKind::E,
        _ => SampleKind::F,
    }
}

#[test]
fn packed_span_shape_boundaries() {
    let clipped = Layout::from_spans(3, 1, 1, 4, &[]).expect("empty spans permit a clipped head");
    assert_eq!(clipped.words(), [4]);
    assert_eq!(clipped.elements_of(3), 1);
    assert_eq!(Layout::from_spans(3, 1, 1, 4, &[Span::Lane]), Err(LayoutError::LaneOutOfRange { column: 3, digit: 0 }));
    assert_eq!(Layout::from_spans(usize::MAX, 1, 1, 1, &[]), Err(LayoutError::Columns(usize::MAX)));
    if let Some(head) = (u32::MAX as usize).checked_add(1) {
        assert_eq!(Layout::from_spans(3, 1, 1, head, &[]), Err(LayoutError::HeadWord(head)));
    }
    assert_eq!(Layout::from_spans(3, 1, D, 3, &[]), Err(LayoutError::LaneOutOfRange { column: 2, digit: 0 }));
}

/// The schedules under `Record` at the lane shape give `tags.json`'s eight tags: v1's step with
/// DR-027's 65 operations at `kl = kh = 8` and its accumulator, and those at the step files'
/// sizes. At v1, `2^19` elements and κ = 17, the step has 25 rounds of 8 elements of E, a proof of
/// 5,952 bytes and an accumulator of 1,978 field elements (DR-033, item 5, computed).
#[test]
fn lane_tags_json() {
    let steps = load_in(LANE_FS, "step.json").cases;
    let at = |label: &str| {
        let case = steps.iter().find(|c| c.str("label") == label).unwrap_or_else(|| panic!("step.json has {label}"));
        StepShape::new(lane_ccs_of(case).summary(), &profile_of(case)).unwrap()
    };
    let mut seen = Vec::new();
    for case in &load_in(LANE_FS, "tags.json").cases {
        let label = case.str("label");
        let (domain, shape) = match label {
            "v1_lane_step" => (STEP_DOMAIN, v1_shape()),
            "v1_lane_acc" => (ACC_DOMAIN, v1_shape()),
            _ => match label.strip_prefix("vectors_acc_") {
                Some(app) => (ACC_DOMAIN, at(app)),
                None => (STEP_DOMAIN, at(label.strip_prefix("vectors_").expect("a vectors_ tag"))),
            },
        };
        let pattern = pattern_of(&if domain == ACC_DOMAIN { record_acc(&shape) } else { record_step(&shape) });
        let params = case.words("params");
        assert_eq!((case.str("domain"), shape.param_words().to_vec()), (domain, params.clone()), "{label}");
        assert_eq!(frames(domain, &params, &pattern), case.hex("input"), "{label}: frames");
        let t = fqs(case, "tag");
        assert_eq!(tag(domain, &params, &pattern), Tag([t[0], t[1]]), "{label}: tag");
        assert_eq!(case.list("pattern").len(), pattern.len(), "{label}: op count");
        seen.push(String::from(label));
    }
    assert_eq!(seen.len(), 8);
    let v1 = v1_shape();
    let tags = StackTags::record(&v1, crate::LaneProtocol::V1);
    assert_eq!(pattern_of(&record_step(&v1)).len(), 65);
    assert_eq!((v1.ell(), v1.kh(), 8 * tags.proof_words(), LaneAccInstance::word_count(&v1)), (25, 8, 5_952, 1_978));
}

/// Each duplex case is its step's transcript under the step's tag: the step pattern at the lane
/// shape, the statement's words then the proof's absorbed, and the verifier's challenges squeezed;
/// each hash case is its step's accumulator digest, `digest_zero_bits` the starting accumulator's.
#[test]
fn lane_transcript_json() {
    let steps = load_in(LANE_FS, "step.json").cases;
    for case in &load_in(LANE_FS, "transcript.json").cases {
        let label = case.str("label");
        let step = steps.iter().find(|c| c.str("label") == case.str("step")).expect("the named step");
        let (key, acc, input, bundle) = statement(step);
        let t = fqs(case, "tag");
        let t = Tag([t[0], t[1]]);
        match case.str("type") {
            "duplex" => {
                assert_eq!(t, key.tags().step(), "{label}");
                let ops = case.list("ops");
                let labels: Vec<Vec<u8>> = ops.iter().map(|o| o.hex("label")).collect();
                let pattern: Vec<PatternOp<'_>> = ops
                    .iter()
                    .zip(&labels)
                    .map(|(o, l)| match o.str("kind") {
                        "absorb" => PatternOp::Absorb { label: l, elems: o.words("elements").len() as u64 },
                        _ => PatternOp::Squeeze { label: l, kind: sample_kind(o.u64("sample")), count: o.u64("count") as u32 },
                    })
                    .collect();
                assert_eq!(pattern, pattern_of(&record_step(key.shape())), "{label}: the step pattern at kl = kh");

                let (mut sponge, mut absorbed, mut outputs) = (Duplex::new(t), Vec::new(), Vec::new());
                for op in &ops {
                    if op.str("kind") == "absorb" {
                        let xs = fqs(op, "elements");
                        sponge.absorb(&xs);
                        absorbed.extend(xs);
                    } else {
                        let mut out = vec![Fq::ZERO; op.u64("count") as usize * sample_kind(op.u64("sample")).elems()];
                        sponge.squeeze(&mut out);
                        outputs.push(out);
                    }
                }
                assert_eq!(outputs.iter().map(|o| words(o)).collect::<Vec<_>>(), case.word_lists("outputs"), "{label}: duplex outputs");

                let st = step.sub("statement");
                let mut statement = fqs(&st, "pp");
                statement.push(fq(st.u64("index")));
                statement.extend(acc.digest());
                statement.extend(codec::to_words(bundle.fresh().elements()));
                statement.extend(if st.has("state") { fqs(&st, "state") } else { Vec::new() });
                statement.extend(codec::decode_words(bundle.proof(), key.proof_len() / 8).unwrap());
                assert_eq!(absorbed, statement, "{label}: the statement's words, then the proof's");

                let (_, tr) = verify_traced(&key, &acc, &input, &bundle).unwrap();
                let mut drawn = vec![codec::to_words(&tr.alpha), codec::to_words(&tr.beta_lo), codec::to_words(&[tr.gamma])];
                drawn.extend(tr.rho.iter().map(|r| codec::to_words(core::slice::from_ref(r))));
                drawn.push(codec::to_words(&tr.lambda));
                let (in_e, in_c) = outputs.split_at(drawn.len());
                assert_eq!(in_e, &drawn[..], "{label}: α, β_lo, γ, ρ and λ⃗");
                let got: Vec<Rq> = in_c.iter().map(|o| *Challenge::from_elems(o).ring()).collect();
                assert_eq!(got, [tr.sigma, tr.delta, tr.alpha_f, tr.c].map(|c| *c.ring()), "{label}: σ, δ, α_F and c");
            }
            "hash" => {
                assert_eq!(t, key.tags().acc(), "{label}");
                assert_eq!((fqs(case, "input"), case.u64("n")), (acc.instance().words(), 4), "{label}: the accumulator's words");
                let mut out = [Fq::ZERO; 4];
                pgl_hash::duplex::hash(t, &acc.instance().words(), &mut out);
                assert_eq!((fqs(case, "output"), out), (acc.digest().to_vec(), *acc.digest()), "{label}");
                if label == "digest_zero_bits" {
                    assert_eq!(acc.instance(), &LaneAccInstance::zero(key.shape()));
                    assert_eq!(acc, LaneAccumulator::initial(&key));
                }
            }
            other => panic!("unknown type {other} in {label}"),
        }
    }
}

/// The verifier: the sizes, both tags, the digest, every challenge, `accept`, the output and its
/// index. The witness is ternary and decodes to `z` through the layout. `acc_w` satisfies the
/// input's equation, and the output satisfies its own at `acc_w + c w` exactly on the unaltered
/// cases. The values, the claims and `F` are the honest prover's but for the one part each altered
/// case changes, and the altered ones are accepted with another output than `cube_folded`'s.
#[test]
fn lane_step_json_verifies() {
    let cases = load_in(LANE_FS, "step.json").cases;
    let folded = cases.iter().find(|c| c.str("label") == "cube_folded").expect("cube_folded");
    let folded = lane_acc_of(&folded.sub("output"));
    for case in &cases {
        let label = case.str("label");
        let (key, acc, input, bundle) = statement(case);
        sizes(case, &key);
        case_tags(case, &key);
        assert_eq!(key.proof_len() as u64, case.u64("proof_len"), "{label}");
        assert_eq!(words(acc.digest()), case.words("acc_digest"), "{label}");
        let (out, tr) = verify_traced(&key, &acc, &input, &bundle).expect("the vectors' proofs verify");
        assert!(case.bool("accept"));
        challenges(&case.sub("challenges"), &tr, label);
        assert_eq!(out.index() as u64, case.u64("output_index"), "{label}");
        assert_eq!(out.instance(), &lane_acc_of(&case.sub("output")), "{label}");
        assert_eq!(verify_lane(&key, &acc, &input, &bundle).as_ref(), Ok(&out), "{label}");

        let setup = zero_key_setup(case, &key);
        assert_eq!(setup.verifier_key(), &key, "{label}");
        let (acc_w, w) = (rqs(case, "acc_w"), rqs(case, "w"));
        decodes(setup.layout(), &w, &fqs(case, "z"), label);
        assert!(holds(&setup, acc.instance(), &acc_w), "{label}: acc_w satisfies the input's equation");
        let next_w: Vec<Rq> = acc_w.iter().zip(&w).map(|(a, b)| *a + *tr.c.ring() * *b).collect();
        let altered = ALTERED.contains(&label);
        assert_eq!(holds(&setup, out.instance(), &next_w), !altered, "{label}: the output's equation at acc_w + c w");
        let expected: &[&str] = match label {
            "F_changed" => &["F"],
            "Y_coefficient_changed" => &["Y1"],
            _ => &[],
        };
        assert_eq!(dishonest(&setup, acc.instance(), &acc_w, &w, out.instance(), &tr), expected, "{label}: the values, the claims and F");
        if altered {
            assert_ne!(out.instance(), &folded, "{label}");
        }
    }
}

/// The prover, byte for byte: each case's statement, `z` (whose layout's encoding is `w`, every
/// column fitting its span) and `acc_w`, with the `F` the case sends, give the case's proof, on 1
/// and 3 threads. `Y_coefficient_changed` is `cube_folded`'s proof with coefficient 1 of `Ŷ_1`'s
/// first coordinate plus one, which the honest prover does not send: its proof differs there
/// alone.
#[test]
fn lane_step_json_proves_byte_exact() {
    for case in &load_in(LANE_FS, "step.json").cases {
        let label = case.str("label");
        let (key, acc, input, bundle) = statement(case);
        let (_, tr) = verify_traced(&key, &acc, &input, &bundle).unwrap();
        let setup = zero_key_setup(case, &key);
        let z = SecretVec::new(fqs(case, "z"));
        let (w1, outside) = encode(setup.layout(), setup.owners(), &z, setup.live_elements(), 2);
        let mut w1 = w1.declassify(Reason::Export);
        w1.resize(key.shape().m(), Rq::ZERO);
        assert_eq!((w1, outside.declassify(Reason::Export)), (rqs(case, "w"), Fq::ZERO), "{label}: encodeLaneC z");

        let sent = case.hex("proof");
        for threads in [1, 3] {
            let cpu = Cpu::default().with_threads(threads);
            let mut w0 = backend::upload(&cpu, SecretVec::new(rqs(case, "acc_w"))).unwrap();
            let (inst, lin) = (acc.instance(), linear(acc.instance()));
            let claims = backend::open_lane_decide(&cpu, &setup, inst.r(), inst.u(), &*w0).unwrap().claims().unwrap();
            let mut kernels = backend::open_lane_step(&cpu, &setup, inst, &lin.weights, &claims, &mut *w0, &z).unwrap();
            let (pp, state) = (key.pp(), [&input[..], bundle.output_state()].concat());
            let stmt = StatementInput { pp: pp.words(), index: acc.index(), acc_digest: acc.digest(), fresh: bundle.fresh().elements(), state: &state };
            let proof = codec::encode_words(&prove_on(&key, &stmt, inst, &lin, &mut *kernels, tr.f.clone()).unwrap().0);
            if label == "Y_coefficient_changed" {
                let shape = key.shape();
                let at = 16 * shape.ell() * shape.kh() + 32 * reading_count(shape) + 8;
                let differ: Vec<usize> = (0..proof.len()).filter(|&i| proof[i] != sent[i]).collect();
                assert_eq!(differ, [at], "{label}, {threads} threads");
                assert_eq!(sent[at], proof[at].wrapping_add(1), "{label}, {threads} threads");
            } else {
                assert_eq!(proof, sent, "{label}, {threads} threads");
            }
        }
    }
}

/// Every rejection fails for Lean's reason, in its order. On every proof that decodes, the three
/// checks are Lean's, and so are the final check with `e` left out of `c_0` and, on `state`,
/// without `P_l(ρ)`. `only_check` is whether the reason's check fails alone: accepted with the cap
/// lifted, on the proof's first `proof_len` bytes, on its words reduced modulo `q`, or, for the
/// final check, always. Every reason fails alone in some case; some case fails only a check of
/// `λ⃗` and some only the final check; and each weakened verifier accepts some case the real one
/// rejects.
#[test]
fn lane_step_reject_json_rejects_for_the_stated_reason() {
    let (mut alone, mut seen, mut count) = (Vec::new(), [false; 4], 0);
    for case in &load_in(LANE_FS, "step_reject.json").cases {
        count += 1;
        let label = case.str("label");
        let (key, acc, input, bundle) = statement(case);
        sizes(case, &key);
        case_tags(case, &key);
        assert_eq!(words(acc.digest()), case.words("acc_digest"), "{label}");
        assert!(!case.bool("accept"));
        let got = verify_lane(&key, &acc, &input, &bundle);
        let reason = case.str("reason");
        match reason {
            "index_at_cap" => assert_eq!(got, Err(Reject::IndexAtCap), "{label}"),
            "length" => assert_eq!(got, Err(Reject::ProofLength), "{label}"),
            "non_canonical" => assert!(matches!(got, Err(Reject::NonCanonicalWord { .. })), "{label}: {got:?}"),
            "final_check" => assert_eq!(got, Err(Reject::FinalCheck), "{label}"),
            other => panic!("unknown reject reason {other} in {label}"),
        }

        let decoded = transcript(&key, &acc, &input, &bundle);
        assert_eq!(decoded.is_ok(), case.has("final_check"), "{label}: the proof decodes");
        if let Ok((state, tr)) = decoded {
            let (shape, summary) = (key.shape(), key.summary());
            let ours = checks(summary, shape, &linear(acc.instance()), &state, &tr);
            let lean = (case.bool("final_check"), case.bool("claim_check_fresh"), case.bool("claim_check_acc"));
            assert_eq!((ours.final_check, ours.fresh_claim, ours.acc_claim), lean, "{label}");
            let without_e = checks(summary, shape, &linear(&with_e(acc.instance(), Rq::ZERO)), &state, &tr).final_check;
            assert_eq!(without_e, case.bool("final_check_without_e"), "{label}");
            let bare = CcsSummary::unpadded(1 << summary.log_rows(), 1 << summary.log_cols(), vec![Vec::new(); shape.s()], summary.terms().to_vec(), shape.state_width()).unwrap();
            let without_public = checks(&bare, shape, &linear(acc.instance()), &state, &tr).final_check;
            let stated = case.has("final_check_without_public").then(|| case.bool("final_check_without_public"));
            assert_eq!(stated, (shape.state_width() > 0).then_some(without_public), "{label}");
            if acc.index() < shape.max_folds() {
                let claims = ours.fresh_claim && ours.acc_claim;
                for (s, hit) in seen.iter_mut().zip([ours.final_check && !claims, claims && !ours.final_check, claims && without_e && !ours.final_check, claims && stated == Some(true) && !ours.final_check]) {
                    *s |= hit;
                }
            }
        }

        let proof = bundle.proof();
        let only = match reason {
            "final_check" => true,
            "index_at_cap" => check_and_fold(&key, &acc, &input, &bundle).is_ok(),
            "length" => proof.len() > key.proof_len() && verify_lane(&key, &acc, &input, &with_proof(&bundle, proof[..key.proof_len()].to_vec())).is_ok(),
            _ => {
                let reduced = proof.chunks(8).flat_map(|w| (u64::from_le_bytes(w.try_into().unwrap()) % Q).to_le_bytes()).collect();
                verify_lane(&key, &acc, &input, &with_proof(&bundle, reduced)).is_ok()
            }
        };
        assert_eq!(only, case.bool("only_check"), "{label}: only_check");
        if only {
            alone.push(String::from(reason));
        }
    }
    assert_eq!(count, 23);
    for reason in ["index_at_cap", "length", "non_canonical", "final_check"] {
        assert!(alone.iter().any(|r| r == reason), "no case fails {reason} alone");
    }
    assert_eq!(seen, [true; 4], "a case failing only a check of λ⃗, only the final check, and one each weakened verifier accepts");
}

/// Each run from the starting accumulator, through `prove_lane`: every step's statement, digest,
/// fresh witness (ternary, decoding to its assignment), its commitment `A w′`, and the bundle
/// `prove_lane` makes from the assignment alone, its output state, commitment and proof Lean's
/// byte for byte; the challenges, the values, claims and `F` the proof carries and that they are
/// the honest prover's, the next accumulator and index, the prover's state the verifier's output,
/// and the next witness `w + c w′` in the backend; then the last state, the bound `128 k`, and the
/// final check, through the backend and on the public witness, its clauses on one thread and the
/// whole on every core. The golden run's pp is golden's DR-011 digest of its seed and its unpadded
/// circuit, which its seeded setup computes.
#[test]
fn lane_run_json() {
    let mut steps_seen = 0;
    for case in RUNS.iter().flat_map(|family| load_in(family, "run.json").cases) {
        let case = &case;
        let label = case.str("label");
        let setup = setup_of(case);
        let key = setup.verifier_key();
        sizes(case, key);
        if case.has("seed") {
            let golden = &load(GOLDEN_CIRCUIT).cases[0];
            let seed: [u8; 32] = case.hex("seed").try_into().unwrap();
            assert_eq!(PpDigest::derive_lane(&ccs_of(golden), setup.layout(), &profile_of(case), &seed), Ok(key.pp()), "{label}: pp");
        }
        let cpu = Cpu::default();
        let mut state = LaneRunState::initial(&setup, &cpu).unwrap();
        let mut w = vec![Rq::ZERO; key.shape().m()];
        for (k, step) in case.list("steps").iter().enumerate() {
            let here = std::format!("{label} step {k}");
            let acc = state.accumulator().clone();
            assert_eq!((acc.index() as u64, acc.instance()), (step.u64("index"), &lane_acc_of(&step.sub("acc"))), "{here}");
            assert_eq!(words(acc.digest()), step.words("acc_digest"), "{here}");
            let (fresh_w, fresh_cm) = (rqs(step, "fresh_w"), rqs(step, "fresh_cm"));
            decodes(setup.layout(), &fresh_w, &fqs(step, "fresh_z"), &here);
            assert_eq!(commit(setup.key(), |j| fresh_w[j]), fresh_cm, "{here}: A w′");
            let (input, outputs) = if step.has("inputs") { (fqs(step, "inputs"), fqs(step, "outputs")) } else { (Vec::new(), Vec::new()) };

            let bundle = prove_lane(&setup, &cpu, &mut state, Assignment::new(fqs(step, "fresh_z"))).expect("an honest step proves");
            assert_eq!((bundle.output_state(), bundle.fresh().elements()), (&outputs[..], &fresh_cm[..]), "{here}");
            assert_eq!((bundle.proof().len() as u64, key.proof_len() as u64), (step.u64("proof_len"), step.u64("proof_len")), "{here}");
            assert_eq!(bundle.proof(), &step.hex("proof")[..], "{here}: proof");

            let (next, tr) = verify_traced(key, &acc, &input, &bundle).expect("the verifier accepts");
            challenges(&step.sub("challenges"), &tr, &here);
            assert_eq!((tr.fresh_values(), tr.acc_values()), (&es(step, "fresh_values")[..], &es(step, "acc_values")[..]), "{here}");
            assert_eq!((tr.fresh_claim(), tr.acc_claim(), &tr.f[..]), (&rqs(step, "fresh_claim")[..], &rqs(step, "acc_claim")[..], &rqs(step, "F")[..]), "{here}");
            assert_eq!((next.index() as u64, next.instance()), (step.u64("next_index"), &lane_acc_of(&step.sub("next_acc"))), "{here}");
            assert_eq!(state.accumulator(), &next, "{here}: the prover's state is the verifier's output");
            assert_eq!(dishonest(&setup, acc.instance(), &w, &fresh_w, next.instance(), &tr), Vec::<&str>::new(), "{here}: the honest prover's values, claims and F");
            for (wj, fj) in w.iter_mut().zip(&fresh_w) {
                wj.mul_acc(tr.c.ring(), fj);
            }
            assert_eq!(w, rqs(step, "next_w"), "{here}: w + c w′");
            assert_eq!(witness(&state), w, "{here}: the backend's witness");
            steps_seen += 1;
        }
        let acc = state.accumulator().clone();
        assert_eq!((acc.instance(), &w), (&lane_acc_of(&case.sub("final_acc")), &rqs(case, "final_w")), "{label}");
        let bound = key.shape().norm_bound(acc.index());
        assert_eq!(bound, case.u64("bound"), "{label}");
        assert_eq!(decide_lane(&setup, &cpu, &state, bound), Ok(case.bool("accept")), "{label}: through the backend");
        assert_eq!(clauses(&setup, acc.instance(), &w, bound), [true; 3], "{label}");
        assert_eq!(lane_decide(&setup, acc.instance(), &w, bound), case.bool("accept"), "{label}: on the public witness");
    }
    assert_eq!(steps_seen, 3 + 3 + 2 + 3, "lane_run's 3 runs and the golden run");
}

/// The final check rejects every case of both `decide_reject.json` files on exactly its clauses,
/// on public data, and through the backend on a state resumed from the case's accumulator and
/// witness; every clause fails alone in some case.
#[test]
fn lane_decide_reject_json() {
    let mut alone = Vec::new();
    for family in RUNS {
        let runs = load_in(family, "run.json").cases;
        let cases = load_in(family, "decide_reject.json").cases;
        assert_eq!(cases.len(), 11, "{family}");
        for case in &cases {
            let label = case.str("label");
            let run = runs.iter().find(|r| r.str("label") == case.str("run")).expect("the named run");
            if case.has("app") {
                assert_eq!((lane_ccs_of(case), rqs(case, "key"), layout_of(case)), (lane_ccs_of(run), rqs(run, "key"), layout_of(run)), "{label}: the run's application, key and layout");
            }
            let setup = setup_of(run);
            let (acc, w, bound) = (lane_acc_of(&case.sub("acc")), rqs(case, "w"), case.u64("bound"));
            let got = clauses(&setup, &acc, &w, bound);
            assert_eq!(got, [case.bool("opening"), case.bool("equation"), case.bool("norm")], "{family} {label}");
            assert!(!case.bool("accept"));
            assert!(!lane_decide(&setup, &acc, &w, bound), "{family} {label}: on the public witness");
            let cpu = Cpu::default();
            let acc = LaneAccumulator::new(setup.verifier_key(), 0, acc).unwrap();
            let state = LaneRunState::resume(&setup, &cpu, acc, Witness::new(w)).unwrap();
            assert_eq!(decide_lane(&setup, &cpu, &state, bound), Ok(false), "{family} {label}: through the backend");
            if let [i] = (0..3).filter(|&i| !got[i]).collect::<Vec<_>>()[..] {
                alone.push(i);
            }
        }
    }
    alone.sort_unstable();
    alone.dedup();
    assert_eq!(alone, [0, 1, 2], "the opening, the equation and the norm each fail alone");
}

/// The lane bytes, on each run of `lane_run/`: every accumulator, the starting one included, and
/// every bundle decode to themselves under the key, the digest recomputed, an instance decodes
/// from its words, and the commitment from its bytes under the lane key; the lengths are the
/// formats'. Every strict prefix of the run's last accumulator and bundle, and each with one byte
/// more, is refused. A word `≥ q` in a field the decoders read is `NonCanonical`, while the proof's
/// words are the verifier's to refuse. Another version is refused, and so are the retired kinds
/// of DR-027's stacked key, accumulator and bundle. The key round-trips, and a key of `ℓ₁ = 0` is
/// refused.
#[test]
fn lane_bytes_round_trip_and_are_exact() {
    for case in &load_in(LANE_RUN, "run.json").cases {
        let label = case.str("label");
        let setup = setup_of(case);
        let key = setup.verifier_key();
        let shape = key.shape();
        let steps = case.list("steps");
        let (mut accs, mut bundles, mut inputs) = (vec![LaneAccumulator::initial(key)], Vec::new(), Vec::new());
        for step in &steps {
            let (input, outputs) = if step.has("inputs") { (fqs(step, "inputs"), fqs(step, "outputs")) } else { (Vec::new(), Vec::new()) };
            let bundle = LaneBundle::new(outputs, Commitment::new(key, rqs(step, "fresh_cm")).unwrap(), step.hex("proof"));
            accs.push(verify_lane(key, accs.last().unwrap(), &input, &bundle).unwrap());
            bundles.push(bundle);
            inputs.push(input);
        }
        for acc in &accs {
            let bytes = acc.to_bytes();
            assert_eq!(bytes.len(), 5 + 4 + 8 * LaneAccInstance::word_count(shape), "{label}");
            assert_eq!(LaneAccumulator::from_bytes(key, &bytes).as_ref(), Ok(acc), "{label}");
            let words = codec::encode_words(&acc.instance().words());
            let mut r = Reader::raw(&words);
            assert_eq!(LaneAccInstance::read(shape, &mut r).as_ref(), Ok(acc.instance()), "{label}");
            assert!(r.is_empty(), "{label}");
        }
        for bundle in &bundles {
            let bytes = bundle.to_bytes();
            assert_eq!(bytes.len(), 5 + 8 * shape.state_width() + codec::RQ_BYTES * shape.kappa() + key.proof_len(), "{label}");
            assert_eq!(LaneBundle::from_bytes(key, &bytes).as_ref(), Ok(bundle), "{label}");
            assert_eq!(Commitment::from_bytes(key, &bundle.fresh().to_bytes()).as_ref(), Ok(bundle.fresh()), "{label}");
        }

        let (acc, bundle) = (accs.last().unwrap(), bundles.last().unwrap());
        let exact = |bytes: Vec<u8>, decodes: &dyn Fn(&[u8]) -> bool| {
            assert!(decodes(&bytes), "{label}");
            for n in 0..bytes.len() {
                assert!(!decodes(&bytes[..n]), "{label}: a prefix of {n} of {} bytes", bytes.len());
            }
            assert!(!decodes(&[&bytes[..], &[0]].concat()), "{label}: {} bytes and one more", bytes.len());
        };
        exact(acc.to_bytes(), &|b| LaneAccumulator::from_bytes(key, b).is_ok());
        exact(bundle.to_bytes(), &|b| LaneBundle::from_bytes(key, b).is_ok());
        exact(key.to_bytes(), &|b| LaneKey::from_bytes(b).is_ok());

        let with_word = |mut bytes: Vec<u8>, at: usize| {
            bytes[at..at + 8].copy_from_slice(&u64::MAX.to_le_bytes());
            bytes
        };
        let acc_bytes = acc.to_bytes();
        // `cm`'s first coefficient, `r`'s first coordinate, `K`'s first entry and `u`'s last coefficient.
        let r_at = 9 + codec::RQ_BYTES * shape.kappa();
        let k_at = r_at + 16 * (shape.ell() + ell2(shape) + 1);
        for at in [9, r_at, k_at, acc_bytes.len() - 8] {
            assert_eq!(LaneAccumulator::from_bytes(key, &with_word(acc_bytes.clone(), at)), Err(FormatError::NonCanonical), "{label}: a word at {at}");
        }
        let bundle_bytes = bundle.to_bytes();
        let fresh_at = 5 + 8 * shape.state_width();
        let mut fields = vec![fresh_at];
        if shape.state_width() > 0 {
            fields.push(5);
        }
        for at in fields {
            assert_eq!(LaneBundle::from_bytes(key, &with_word(bundle_bytes.clone(), at)), Err(FormatError::NonCanonical), "{label}: a word at {at}");
        }
        let changed = LaneBundle::from_bytes(key, &with_word(bundle_bytes.clone(), fresh_at + codec::RQ_BYTES * shape.kappa())).expect("the proof's words are not the decoder's");
        assert_eq!(verify_lane(key, &accs[accs.len() - 2], inputs.last().unwrap(), &changed), Err(Reject::NonCanonicalWord { word: 0 }), "{label}");

        let mut other_version = acc_bytes.clone();
        other_version[4] = 2;
        assert_eq!(LaneAccumulator::from_bytes(key, &other_version), Err(FormatError::Version(2)), "{label}");
        let with_kind = |mut bytes: Vec<u8>, kind: u8| {
            bytes[3] = kind;
            bytes
        };
        assert_eq!(LaneAccumulator::from_bytes(key, &with_kind(acc_bytes.clone(), 7)), Err(FormatError::Header), "{label}: kind 7, retired");
        assert_eq!(LaneBundle::from_bytes(key, &with_kind(bundle_bytes.clone(), 8)), Err(FormatError::Header), "{label}: kind 8, retired");
        assert_eq!(LaneKey::from_bytes(&with_kind(key.to_bytes(), 1)), Err(FormatError::Header), "{label}: kind 1, retired");
        assert_eq!(LaneKey::from_bytes(&key.to_bytes()).as_ref(), Ok(key), "{label}: the key round-trips");
        let mut flat = key.to_bytes();
        flat[17..21].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(LaneKey::from_bytes(&flat), Err(FormatError::Invalid), "{label}: ℓ₁ = 0 has 64 rows, below the lane cube's");
    }
}

/// The layout's rules: the constant column holds no lane, every lane lies inside the `m`
/// elements, no lane is two digits', and `m ≤ 2^24`. `Layout::from_spans` with no spans is
/// `Layout::new` on the spans of its rule, or the error `Layout::new` gives on them, and on mixed
/// spans it is Lean's closed form (`spanPlace`), its words `spanWords`. A setup refuses a layout of another
/// number of columns or elements, and a shape refuses κ above 17 and fewer than `2^7` rows.
#[test]
fn layout_and_lane_shape_rules() {
    let span = |lanes: &[(u32, u32)]| lanes.to_vec();
    assert_eq!(Layout::new(2, &[]), Err(LayoutError::ConstantColumn));
    assert_eq!(Layout::new(2, &[span(&[(0, 0)])]), Err(LayoutError::ConstantColumn));
    assert_eq!(Layout::new(2, &[span(&[]), span(&[(2, 0)])]), Err(LayoutError::LaneOutOfRange { column: 1, digit: 0 }));
    assert_eq!(Layout::new(2, &[span(&[]), span(&[(1, 3), (0, 64)])]), Err(LayoutError::LaneOutOfRange { column: 1, digit: 1 }));
    assert_eq!(Layout::new(2, &[span(&[]), span(&[(1, 3)]), span(&[(0, 1), (1, 3)])]), Err(LayoutError::LaneTwice { column: 2, digit: 1 }));
    assert_eq!(Layout::new((1 << 24) + 1, &[span(&[])]), Err(LayoutError::Elements((1 << 24) + 1)));
    let layout = Layout::new(2, &[span(&[]), span(&[(1, 63), (0, 0)]), span(&[(0, 5)])]).unwrap();
    assert_eq!((layout.columns(), layout.m(), layout.span(1).collect::<Vec<_>>()), (3, 2, vec![(1, 63), (0, 0)]));
    // Digits `−1, 1` on `(1, 63)` and `(0, 0)` decode to `−1 + 3 = 2`, and a digit `1` on `(0, 5)` to 1.
    let mut w = [Rq::ZERO; 2];
    w[1].coeffs_mut()[63] = -Fq::ONE;
    w[0].coeffs_mut()[0] = Fq::ONE;
    w[0].coeffs_mut()[5] = Fq::ONE;
    assert_eq!(layout.decode(&w), [Fq::ONE, Fq::reduce(2), Fq::ONE]);
    for (c, z) in layout.decode(&w).into_iter().enumerate() {
        assert_eq!(column_value(&layout, c, &Rq::ONE, |k| w[k]).coeff(0), z, "column {c}");
    }
    assert_eq!(column_value(&layout, 1, &Rq::ONE, |k| w[k]).coeffs()[..D].iter().filter(|c| **c != Fq::ZERO).count(), 2, "X^{{−63}} w_1 and 3 w_0");

    // A span layout with no spans, `head` its columns: column c > 0 on lanes `digits (c − 1)` to
    // `digits c − 1`, lane l coefficient l mod 64 of element l / 64, as the rule.
    let rule = |columns: u32, m: usize, digits: u32| {
        let lanes = |c: u32| (0..digits).map(move |i| digits * (c - 1) + i).map(|l| (l / D as u32, l % D as u32));
        Layout::new(m, &(0..columns).map(|c| if c == 0 { Vec::new() } else { lanes(c).collect() }).collect::<Vec<_>>())
    };
    for (columns, m, digits) in [(1, 1, 41), (8, 8, 41), (8, 16, 64), (8, 16, 0), (16, 8, 0), (9, 8, 41), (2, 1, 3), (2, 2, 65), (4, 1, 65), (4, 2, 65), (4, (1 << 24) + 1, 1)] {
        let by = Layout::from_spans(columns as usize, m, digits as usize, columns as usize, &[]);
        assert_eq!(by.as_ref().map(lanes), rule(columns, m, digits).as_ref().map(lanes), "{columns} columns on {m} elements in {digits} digits");
        if let Ok(layout) = by {
            let reach = (1..=columns as usize).map(|n| layout.elements_of(n)).collect::<Vec<_>>();
            assert_eq!(reach, (1..=columns as usize).map(|n| (digits as usize * (n - 1)).div_ceil(D)).collect::<Vec<_>>(), "the first n columns' lanes, 64 to an element");
            assert_eq!(layout.words(), vec![columns], "its words in pp: the head and no span");
        }
    }
    assert_eq!(Layout::from_spans(0, 2, 41, 1, &[]), Err(LayoutError::ConstantColumn));
    assert_eq!(Layout::from_spans(4, 2, 41, 0, &[]), Err(LayoutError::ConstantColumn));
    assert_eq!(rule(2, 2, 1).map(|l| l.words()), Ok(vec![]), "a layout given lane by lane has no words");
    // Lean's closed form (`spanPlace`): F''s two columns on lanes 0 to 81, then each span on the
    // next lanes in column order, the field spans on 41 and the lane spans on one, 230 lanes on 4
    // elements, both field values across two.
    let spans: Vec<Span> = (0..68).map(|j| if j == 10 || j == 40 { Span::Field } else { Span::Lane }).collect();
    let mixed = Layout::from_spans(128, 7, 41, 3, &spans).expect("fits 7 elements");
    let on = |from: usize, to: usize| (from..to).map(|l| (l / D, l % D)).collect::<Vec<_>>();
    assert_eq!((mixed.span(13).collect::<Vec<_>>(), mixed.span(43).collect::<Vec<_>>()), (on(92, 133), on(162, 203)), "the field spans, (1, 28) to (2, 4) and (2, 34) to (3, 10)");
    assert_eq!((mixed.span(3).collect::<Vec<_>>(), mixed.span(12).collect::<Vec<_>>(), mixed.span(14).collect::<Vec<_>>()), (vec![(1, 18)], vec![(1, 27)], vec![(2, 5)]), "the lanes in column order, after a field span's 41");
    assert_eq!((mixed.span(70).collect::<Vec<_>>(), mixed.width(71), mixed.elements_of(128)), (vec![(3, 37)], 0, 4), "the last lane, 229, on element 3");
    let w = mixed.words();
    assert_eq!((w[0], w.len(), w[11], w[12]), (3, 69, 1, 0), "the head, then 0 a lane and 1 a field value");
    assert_eq!(Layout::from_spans(128, 3, 41, 3, &spans), Err(LayoutError::LaneOutOfRange { column: 43, digit: 30 }), "the second field value past 3 elements' 192 lanes");

    let summary = |rows: usize| CcsSummary::unpadded(rows, 4, vec![Vec::new(); 3], super::r1cs_terms(), 0).unwrap();
    assert_eq!(StepShape::new(&summary(64), &Profile::V1), Err(ShapeError::LaneRows(6)));
    assert_eq!(StepShape::new(&summary(128), &Profile::V1.with_kappa(18)), Err(ShapeError::Kappa(18)));
    let shape = StepShape::new(&summary(128), &Profile::V1).unwrap();
    assert_eq!((shape.ell1(), shape.ellz(), shape.m(), shape.ell(), shape.kh()), (1, 2, 2, 7, 4));

    let ccs = Ccs::unpadded(128, 4, vec![Vec::new(); 3], super::r1cs_terms(), 0).unwrap();
    let pp = PpDigest::from_words([Fq::ZERO; 4]);
    let key = || KeySpec::Explicit { rows: vec![Rq::ZERO; 4], pp };
    let profile = Profile::V1.with_kappa(2);
    let wide = Layout::new(2, &[span(&[]), span(&[(0, 0)])]).unwrap();
    assert_eq!(LaneSetup::new(ccs.clone(), wide, profile, key()).err(), Some(SetupError::Layout), "two columns for four");
    let three = Layout::new(3, &[span(&[]), span(&[]), span(&[]), span(&[])]).unwrap();
    assert_eq!(LaneSetup::new(ccs.clone(), three, profile, key()).err(), Some(SetupError::Layout), "three elements for two");
    let four = || Layout::new(2, &[span(&[]), span(&[]), span(&[]), span(&[])]).unwrap();
    assert!(LaneSetup::new(ccs.clone(), four(), profile, key()).is_ok());
    let spans = Layout::from_spans(4, 2, 0, 4, &[]).unwrap();
    let pp_on = |layout: &Layout| PpDigest::derive_lane(&ccs, layout, &profile, &[3; 32]).unwrap();
    assert_eq!(LaneSetup::new(ccs.clone(), spans.clone(), profile, KeySpec::Seed([3; 32])).map(|s| s.verifier_key().pp()), Ok(pp_on(&spans)), "a span layout's pp");
    assert_eq!((lanes(&spans), spans.words(), four().words()), (lanes(&four()), vec![4], vec![]), "the same lanes, one with the words of its spans");
    assert_ne!(pp_on(&spans), pp_on(&four()), "the layout's words enter pp");
    // A CCS of 64 rows pads to the 128 lanes; one of 256 rows has no layout on 128 lanes.
    let short = Ccs::unpadded(64, 4, vec![Vec::new(); 3], super::r1cs_terms(), 0).unwrap();
    let padded = LaneSetup::new(short, four(), profile, key()).unwrap();
    assert_eq!(padded.verifier_key().summary(), ccs.summary(), "padded to the lane cube's rows");
    let tall = Ccs::unpadded(256, 4, vec![Vec::new(); 3], super::r1cs_terms(), 0).unwrap();
    assert_eq!(LaneSetup::new(tall, four(), profile, key()).err(), Some(SetupError::Layout), "more rows than lanes");
}

/// An application on the lane cube whose layout takes every shape a span may: on `m = 4` elements
/// (256 rows, 16 columns, R1CS, κ = 2, a seeded key), eight bits packed on element 0 seven lanes
/// apart, a field value on element 1 alone, a value of 20 digits on element 2's last 14 lanes and
/// element 3's first 6, a value of 3 digits on element 3's lanes 10, 20 and 30, their product
/// on element 2's first 41 lanes, and three columns of width 0, one read by a row. Its
/// rows lie in every element's block of 64, and two read column 0.
fn awkward() -> (Ccs, Layout) {
    let cell = |row: u32, col: u32, val: i64| Cell { row, col, val: Fq::from_i64(val) };
    let (mut a, mut b, mut c) = (Vec::new(), Vec::new(), Vec::new());
    for (k, &row) in [5u32, 70, 130, 200, 6, 71, 131, 201].iter().enumerate() {
        let col = k as u32 + 1;
        a.push(cell(row, col, 1));
        b.push(cell(row, col, 1));
        c.push(cell(row, col, 1));
    }
    // z_9 · z_11 = z_12, 2 z_10 · 1 = 2 z_10, z̄_13 · 1 = 0 (column 13 has no lane, so it reads 0),
    // and 1 · 1 = 1.
    a.extend([cell(255, 9, 1), cell(40, 10, 2), cell(100, 13, 1), cell(150, 0, 1)]);
    b.extend([cell(255, 11, 1), cell(40, 0, 1), cell(100, 0, 1), cell(150, 0, 1)]);
    c.extend([cell(255, 12, 1), cell(40, 10, 2), cell(150, 0, 1)]);
    let ccs = Ccs::unpadded(256, 16, vec![a, b, c], super::r1cs_terms(), 0).unwrap();
    let mut spans: Vec<Vec<(u32, u32)>> = vec![Vec::new()];
    spans.extend((0..8).map(|k| vec![(0, 3 + 7 * k)]));
    spans.push((0..41).map(|t| (1, t)).collect());
    spans.push((50..64).map(|t| (2, t)).chain((0..6).map(|t| (3, t))).collect());
    spans.push(vec![(3, 10), (3, 20), (3, 30)]);
    spans.push((0..41).map(|t| (2, t)).collect());
    spans.extend([Vec::new(), Vec::new(), Vec::new()]);
    (ccs, Layout::new(4, &spans).unwrap())
}

/// An assignment of [`awkward`]: bits from `seed`, `z_9` any field value, `z_11` of 3 digits,
/// `z_12 = z_9 z_11`, `z_10` of 20 digits, and the unread columns any value.
fn awkward_z(seed: u64) -> Vec<Fq> {
    let mut x = seed;
    let mut next = move || {
        x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0x2545_F491_4F6C_DD1D);
        x >> 3
    };
    let mut z = vec![Fq::ZERO; 16];
    z[0] = Fq::ONE;
    for v in &mut z[1..=8] {
        *v = Fq::reduce(next() & 1);
    }
    z[9] = Fq::reduce(next());
    z[11] = Fq::from_i64((next() % 27) as i64 - 13);
    z[12] = z[9] * z[11];
    z[10] = Fq::from_i64((next() % 3_486_784_401) as i64 - 1_743_392_200);
    z[13] = Fq::reduce(5);
    z[14] = Fq::reduce(next());
    z[15] = -Fq::ONE;
    z
}

/// Three honest steps of [`awkward`] through `prove_lane` on 1 and 3 threads give the same
/// bundles, each accepted by the verifier as the prover's self-check requires, and the final check
/// accepts, through the backend and on the public witness. The prover's claims of the witness at
/// the carried point, by the pieces of an element, are the final check's by column on one thread and
/// on three. An assignment whose 3-digit column holds 14 fails round 0's sum and leaves the state
/// as it was, and so does one whose bit is 2 (a row then fails).
#[test]
fn awkward_layout_proves() {
    let (ccs, layout) = awkward();
    let mut bundles: Vec<Vec<Vec<u8>>> = Vec::new();
    for threads in [1, 3] {
        let setup = LaneSetup::new(ccs.clone(), layout.clone(), Profile::V1.with_kappa(2), KeySpec::Seed([7; 32])).unwrap();
        let cpu = Cpu::default().with_threads(threads);
        let mut state = LaneRunState::initial(&setup, &cpu).unwrap();
        let mut input = Vec::new();
        let mut sent = Vec::new();
        for step in 0..3 {
            let z = awkward_z(step);
            let mut w1 = encode(setup.layout(), setup.owners(), &SecretVec::new(z.clone()), setup.live_elements(), threads).0.declassify(Reason::Export);
            w1.resize(4, Rq::ZERO);
            decodes(setup.layout(), &w1, &[&z[..13], &[Fq::ZERO; 3]].concat(), "awkward");
            let before = state.accumulator().clone();
            let bundle = prove_lane(&setup, &cpu, &mut state, Assignment::new(z)).expect("an honest step proves");
            assert_eq!(verify_lane(setup.verifier_key(), &before, &input, &bundle).as_ref(), Ok(state.accumulator()), "step {step}");
            input = bundle.output_state().to_vec();
            sent.push(bundle.to_bytes());
        }
        bundles.push(sent);
        let acc = state.accumulator().clone();
        let bound = setup.verifier_key().shape().norm_bound(acc.index());
        assert_eq!(decide_lane(&setup, &cpu, &state, bound), Ok(true), "{threads} threads");
        let w = witness(&state);
        assert!(lane_decide(&setup, acc.instance(), &w, bound), "{threads} threads: on the public witness");
        let inst = acc.instance();
        for t in [1, 3] {
            let secret: Vec<Rq> = secret_claims::<1, crate::support::backend::Scaled>(setup.private_matrices(), setup.columns(), setup.owners(), 16, &[*inst.u()], |j| [Secret::new(w[j])], 4, setup.used_rows(), inst.r(), t, None).declassify(Reason::Export);
            assert_eq!(secret, claims(&setup, inst.u(), |j| w[j], inst.r(), t), "{threads} threads, claims on {t}");
        }

        for (column, value, why) in [(11, Fq::reduce(14), "a 3-digit column holding 14"), (1, Fq::reduce(2), "a bit holding 2")] {
            let mut z = awkward_z(9);
            z[column] = value;
            let (before, w_before) = (state.accumulator().clone(), witness(&state));
            assert_eq!(prove_lane(&setup, &cpu, &mut state, Assignment::new(z)).err(), Some(ProveError::RoundSum), "{why}");
            assert_eq!((state.accumulator(), witness(&state)), (&before, w_before), "{why}: the state is as it was");
        }
    }
    assert_eq!(bundles[0], bundles[1], "the same bundles on 1 and 3 threads");
}

/// The digits of a column of `width` lanes: the first `width` balanced ternary digits of
/// `centre(z)`, which give it back exactly when it fits, `|c| ≤ (3^width − 1)/2`, and `outside` is
/// 1 exactly when it does not; every value fits 41 digits or more. Lean's `balDigits 3 1 width`
/// (here on `i128`, with its clamp) gives the same digits on every value that fits.
#[test]
fn lane_digits_fit_their_width() {
    fn bal_digits(width: u32, x: i128) -> Vec<i128> {
        let reach = |s: u32| (3i128.pow(s) - 1) / 2;
        let mut out = Vec::new();
        let mut x = x;
        for s in (0..width).rev() {
            let y = ((x + 1).div_euclid(3)).clamp(-reach(s), reach(s));
            out.push(x - 3 * y);
            x = y;
        }
        out
    }
    let half = (Q - 1) / 2;
    for width in [1usize, 2, 3, 5, 20, 40, 41, 64] {
        let reach = (3i128.pow(width.min(41) as u32) - 1).min(2 * half as i128) / 2;
        let mut values: Vec<i128> = vec![0, 1, -1, reach, -reach, half as i128, -(half as i128)];
        values.extend([reach + 1, -reach - 1, reach - 1, 2 * reach + 1]);
        for c in values.into_iter().filter(|c| c.unsigned_abs() <= half as u128) {
            let (digits, outside) = Secret::new(Fq::from_i64(c as i64)).lane_digits(width);
            let digits: Vec<i64> = digits.iter().map(|d| d.declassify(Reason::Export).centre()).collect();
            let fits = c.unsigned_abs() <= reach as u128;
            assert_eq!(outside.declassify(Reason::Export), Fq::reduce(u64::from(!fits)), "width {width}, value {c}");
            assert!(digits[width.min(D)..].iter().all(|&d| d == 0) && digits.iter().all(|d| d.abs() <= 1), "width {width}, value {c}");
            let value: i128 = digits.iter().rev().fold(0, |acc, &d| 3 * acc + d as i128);
            assert_eq!(value == c, fits, "width {width}, value {c}: the digits give it back exactly when it fits");
            if fits && width <= 41 {
                let lean: Vec<i64> = bal_digits(width as u32, c).into_iter().map(|d| d as i64).collect();
                assert_eq!(digits[..width], lean[..], "width {width}, value {c}: Lean's balDigits");
            }
        }
    }
}

/// One honest step at v1's size, κ = 17 and `2^19` ring elements, so `2^25` lanes and rows:
/// golden's Poseidon2 application, its 256 columns each a field value on 41 lanes as in
/// `lane_golden/`, its 256 rows padded to the lane cube's, and a seeded key. It proves golden's
/// three steps from the starting state, each checked by the prover's own verifier, prints each
/// step's time, the setup's and the final check's, which accepts through the backend, and the
/// step's peak heap as the CPU backend computes it (`lane_step_bytes`, read from its refusal under
/// a budget of 1 byte). The measured peak is the process's, `/usr/bin/time -l` on the test binary.
///
/// `cargo test --release -p protogalattice --lib lane_step_at_v1 -- --ignored --nocapture`
#[test]
#[ignore = "a step at 2^19 elements: run in release"]
fn lane_step_at_v1() {
    use std::time::Instant;
    let run = &load_in(LANE_GOLDEN, "run.json").cases[0];
    let m = 1 << 19;
    let t = Instant::now();
    let setup = LaneSetup::new(ccs_of(&load(GOLDEN_CIRCUIT).cases[0]), golden_layout(m), Profile::V1, KeySpec::Seed([0x30; 32])).unwrap();
    let shape = setup.verifier_key().shape();
    assert_eq!((shape.kappa(), shape.m(), shape.ell(), shape.kh()), (17, m, 25, 8), "v1's shape");
    std::println!("v1 lane setup: {:.3} s", t.elapsed().as_secs_f64());
    let cpu = Cpu::default();
    let mut state = LaneRunState::initial(&setup, &cpu).unwrap();
    let z = Assignment::new(fqs(&run.list("steps")[0], "fresh_z"));
    match prove_lane(&setup, &Cpu::with_memory_limit(1), &mut state, z) {
        Err(ProveError::Backend(BackendError::TooLarge { what, bytes, .. })) => std::println!("v1 lane {what}: {bytes} bytes at its peak (computed)"),
        other => panic!("a budget of 1 byte refuses the step: {other:?}"),
    }
    for (k, step) in run.list("steps").iter().enumerate() {
        let t = Instant::now();
        let bundle = prove_lane(&setup, &cpu, &mut state, Assignment::new(fqs(step, "fresh_z"))).expect("an honest step proves");
        std::println!("v1 lane step {k}: {:.3} s, a proof of {} bytes", t.elapsed().as_secs_f64(), bundle.proof().len());
    }
    let t = Instant::now();
    let bound = shape.norm_bound(state.accumulator().index());
    assert_eq!(decide_lane(&setup, &cpu, &state, bound), Ok(true));
    std::println!("v1 lane final check: {:.3} s", t.elapsed().as_secs_f64());
}

/// One honest step at v1's size on a packed fill: `2^20 − 1` bit columns, 64 a ring element
/// on the first `2^14` of the `2^19` elements, each bounded by its row `x · x = x`, `2^20` rows
/// padded to `2^25`, κ = 17 and a seeded key. It proves two steps from the starting state, prints
/// each step's time and the computed peak, and the final check accepts through the backend.
///
/// `cargo test --release -p protogalattice --lib lane_packed_step_at_v1 -- --ignored --nocapture`
#[test]
#[ignore = "a packed step at 2^19 elements: run in release"]
fn lane_packed_step_at_v1() {
    use std::time::Instant;
    let (m, cols) = (1usize << 19, 1usize << 20);
    let bits: Vec<Cell> = (1..cols as u32).map(|c| Cell { row: c - 1, col: c, val: Fq::ONE }).collect();
    let ccs = Ccs::unpadded(cols, cols, vec![bits.clone(), bits.clone(), bits], super::r1cs_terms(), 0).unwrap();
    let spans: Vec<Vec<(u32, u32)>> = (0..cols as u32).map(|c| if c == 0 { Vec::new() } else { std::vec![((c - 1) / 64, (c - 1) % 64)] }).collect();
    let t = Instant::now();
    let setup = LaneSetup::new(ccs, Layout::new(m, &spans).unwrap(), Profile::V1, KeySpec::Seed([0x31; 32])).unwrap();
    std::println!("v1 packed setup: {:.3} s", t.elapsed().as_secs_f64());
    let z = |seed: u64| Assignment::new((0..cols as u64).map(|c| if c == 0 { Fq::ONE } else { Fq::reduce((c.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seed) >> 63) }).collect());
    let cpu = Cpu::default();
    let mut state = LaneRunState::initial(&setup, &cpu).unwrap();
    match prove_lane(&setup, &Cpu::with_memory_limit(1), &mut state, z(0)) {
        Err(ProveError::Backend(BackendError::TooLarge { what, bytes, .. })) => std::println!("v1 packed {what}: {bytes} bytes at its peak (computed)"),
        other => panic!("a budget of 1 byte refuses the step: {other:?}"),
    }
    for k in 0..2 {
        let t = Instant::now();
        prove_lane(&setup, &cpu, &mut state, z(k)).expect("an honest step proves");
        std::println!("v1 packed step {k}: {:.3} s", t.elapsed().as_secs_f64());
    }
    let bound = setup.verifier_key().shape().norm_bound(state.accumulator().index());
    assert_eq!(decide_lane(&setup, &cpu, &state, bound), Ok(true));
}

#[test]
fn empty_accumulator_claims_match_a_full_zero_witness() {
    let case = load_in(LANE_FS, "step.json").cases.into_iter().next().unwrap();
    let (key, _, _, _) = statement(&case);
    let setup = zero_key_setup(&case, &key);
    let shape = key.shape();
    let z = SecretVec::new(fqs(&case, "z"));
    let point = es(&case.sub("challenges"), "r");
    let cpu = Cpu::default().with_threads(1);
    for slack in [Rq::ZERO, Rq::ONE] {
        let init = LaneAccInstance::zero(shape);
        let acc = LaneAccInstance::new(init.cm().to_vec(), init.r().to_vec(), init.generators().clone(), init.y().to_vec(), init.beta().to_vec(), *init.e(), slack);
        let weights = linear(&acc).weights;
        let carried = SecretVec::zeros(shape.claim_rows());
        let mut empty = backend::Backend::zero_witness(&cpu, shape.m()).unwrap();
        let mut full = backend::upload(&cpu, SecretVec::zeros(shape.m())).unwrap();
        let a = backend::open_lane_step(&cpu, &setup, &acc, &weights, &carried, &mut *empty, &z).unwrap().claims(&point).unwrap().declassify(Reason::Export);
        let b = backend::open_lane_step(&cpu, &setup, &acc, &weights, &carried, &mut *full, &z).unwrap().claims(&point).unwrap().declassify(Reason::Export);
        assert_eq!(a, b);
        assert_eq!(a.len(), 2 * shape.claim_rows());
    }
}

#[test]
fn seventh_power_gate_uses_both_public_and_private_row_support() {
    // Block 0 has only A·B−C. Blocks 1 and 2 read S from a public and a private column respectively.
    let constant = |row| Cell { row, col: 0, val: Fq::ONE };
    let ccs = Ccs::unpadded(256, 4, vec![
        vec![constant(0)], vec![constant(0)], vec![constant(0), constant(65), constant(129)],
        vec![Cell { row: 65, col: 2, val: Fq::ONE }, Cell { row: 129, col: 3, val: Fq::ONE }],
    ], crate::circuit::ccs::row::terms(), 1).unwrap();
    let layout = Layout::from_spans(4, 4, 41, 3, &[Span::Lane]).unwrap();
    let setup = LaneSetup::new(ccs, layout, Profile::V1.with_kappa(2), KeySpec::Seed([7; 32])).unwrap();
    let cpu = Cpu::default().with_threads(2);
    for (public, private, valid) in [(1, 1, true), (0, 1, false), (1, 0, false)] {
        let mut state = LaneRunState::initial(&setup, &cpu).unwrap();
        let initial = state.accumulator().clone();
        let z = Assignment::new(vec![Fq::ONE, Fq::ZERO, Fq::reduce(public), Fq::reduce(private)]);
        let bundle = prove_lane(&setup, &cpu, &mut state, z);
        if valid {
            assert_eq!(verify_lane(setup.verifier_key(), &initial, &[Fq::ZERO], &bundle.unwrap()).as_ref(), Ok(state.accumulator()));
        } else {
            assert!(bundle.is_err());
            assert_eq!(state.accumulator(), &initial);
        }
    }
}

#[test]
fn packed_encoding_matches_scattered_encoding_through_partial_rings() {
    // The 41-digit shape crosses both ring and worker tile boundaries. Narrower field
    // spans and singleton lanes include invalid values on either side of the retained prefix.
    for width in [0, 1, 3, 41, 67] {
        let spans: Vec<_> = (0..194).map(|c| if c % 3 == 0 { Span::Lane } else { Span::Field }).collect();
        let packed = Layout::from_spans(208, 256, width, 3, &spans).unwrap();
        let lanes: Vec<Vec<_>> = (0..packed.columns())
            .map(|c| packed.span(c).map(|(k, t)| (k as u32, t as u32)).collect())
            .collect();
        let scattered = Layout::new(256, &lanes).unwrap();
        let owners = |layout: &Layout| {
            let owners = crate::folding::Owners::new(layout);
            (0..=layout.m()).map(|k| {
                let expected: Vec<_> = owners.of(k).map(|o| (o.column as usize, o.digit as usize, o.t as usize)).collect();
                let mut grouped = Vec::new();
                owners.visit_columns(k, |c, digit, lanes| grouped.extend(lanes.enumerate().map(|(i, t)| (c, digit + i, t))));
                assert_eq!(grouped, expected);
                if let Some(cols) = owners.single_digit_columns(k) {
                    assert_eq!(cols.enumerate().map(|(t, c)| (c, 0, t)).collect::<Vec<_>>(), expected);
                }
                grouped
            }).collect::<Vec<_>>()
        };
        assert_eq!(owners(&packed), owners(&scattered));
        let input: Vec<_> = (0..packed.columns()).map(|c| Secret::new(Fq::from_i64((c * c) as i64 - 8000))).collect();
        for elements in [0, 1, 63, 64, 65, 256] {
            let run = |layout: &Layout| {
                let (w, outside) = encode(layout, &crate::folding::Owners::new(layout), &input, elements, 2);
                (w.declassify(Reason::Export), outside.declassify(Reason::Export))
            };
            assert_eq!(run(&packed), run(&scattered), "width {width}, prefix {elements}");
        }
    }
}

#[cfg(all(feature = "cuda", target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
#[test]
fn each_cuda_kernel_gives_the_cpus_values() {
    use crate::support::backend::CudaBackend;
    use pgl_arith::E;
    if !super::host_has_an_nvidia_gpu() {
        return;
    }
    let cpu = Cpu::default();
    let cuda = CudaBackend::open(cpu).unwrap();
    let backends: [&dyn backend::Backend; 2] = [&cpu, &cuda];
    let e = |i: u64| E { re: Fq::reduce(i.wrapping_mul(0x9e37_79b9_7f4a_7c15)), im: Fq::reduce(i.wrapping_mul(0xc2b2_ae3d_27d4_eb4f)) };
    for case in &load_in(LANE_FS, "step.json").cases {
        let label = case.str("label");
        let (key, acc, _, _) = statement(case);
        let setup = zero_key_setup(case, &key);
        let z = SecretVec::new(fqs(case, "z"));
        let (inst, lin) = (acc.instance(), linear(acc.instance()));
        let point = es(&case.sub("challenges"), "r");
        let alpha: Vec<E> = (0..key.shape().ell() as u64).map(|i| e(i + 1)).collect();
        let beta: Vec<E> = (0..6).map(|i| e(i + 100)).collect();
        let seen: Vec<_> = backends
            .iter()
            .map(|backend| {
                let mut w0 = backend::upload(*backend, SecretVec::new(rqs(case, "acc_w"))).unwrap();
                let carried = backend::open_lane_decide(*backend, &setup, inst.r(), inst.u(), &*w0).unwrap().claims().unwrap();
                let mut kernels = backend::open_lane_step(*backend, &setup, inst, &lin.weights, &carried, &mut *w0, &z).unwrap();
                let commitment = kernels.commit().unwrap().declassify(Reason::Export);
                let claims = kernels.claims(&point).unwrap().declassify(Reason::Export);
                let rounds: Vec<Vec<E>> = {
                    let mut oracle = kernels.sumcheck(&alpha, &beta, e(77)).unwrap();
                    (0..alpha.len() as u64)
                        .map(|j| {
                            let evals = oracle.evals(key.shape().kh()).unwrap().declassify(Reason::Export);
                            oracle.bind(e(j + 1000));
                            evals
                        })
                        .collect()
                };
                drop(kernels);
                (carried.declassify(Reason::Export), commitment, claims, rounds)
            })
            .collect();
        assert_eq!(seen[1], seen[0], "{label}");
    }
}
