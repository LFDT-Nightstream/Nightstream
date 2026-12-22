//! Byte-exact conformance against Lean's Milestone 5 `key28` balanced radix-7 vectors:
//! - `vectors/params/v2_key28.json` (`Spec/Parameters/V2Key28.lean`, `Proofs/Parameters/Adps16Gate.lean`)
//! - `vectors/lane_fs_key28/radix7_step.json` (`Proofs/Folding/Lane/RadixLayout.lean`, `Proofs/IVC/Scheme/V2Key28.lean`)
//! - `vectors/lane_package_key28/` (`Proofs/FPrime/V2Key28.lean`, `Implementation/Export/Circuits/LanePackageKey28Vectors.lean`)
//!
//! Also covers multi-step radix-7 folding, adversarial `±4` digit forgery rejection, and `key19` `κ = 16`
//! compression / `VK2` / wire-kind separation tests.

use std::vec;
use std::vec::Vec;

use pgl_arith::{D, DRAW, E, Fq, Rq};
use pgl_hash::bounded_nonce::{self, BoundedNonceProfile, BoundedNonceReject};
use pgl_testvec::{Case, circuit_files, load_json, package_file};

use super::package::{circuit_is_leans, hex, words};
use crate::circuit::apps::chain;
use crate::circuit::ccs::shape::{Profile, StepShape};
use crate::circuit::ccs::{Ccs, Cell, row};
use crate::circuit::fprime::assembly::LaneAssembly;
use crate::circuit::fprime::package::Package;
use crate::folding::{
    LaneAccInstance, LaneAccumulator, LaneKey, LaneProtocol, LaneRunState, LaneSetup, Layout,
    Span, StackTags, decide_lane, prove_lane, verify_lane,
};
use crate::lifecycle::LaneIvcKey;
use crate::support::backend::{
    Assignment, Cpu, REACH7, Reason, Secret, SecretVec, balanced_step, nc7,
};
use crate::support::sumcheck::FORGE_ROUND_SUM;
use crate::support::commitment::{KeySpec, SetupError};
use crate::support::prover::ProveError;

fn empty_lane_ccs(log_m: usize) -> Ccs {
    let rows = 1usize << (6 + log_m);
    let cols = 1usize << 4;
    let mats = vec![Vec::new(); row::MATRICES];
    Ccs::unpadded(rows, cols, mats, row::terms(), 4).expect("empty lane CCS")
}

#[test]
fn params_v2_key28_vectors_match_lean() {
    let root = Case(load_json("params/v2_key28.json"));
    assert_eq!(root.str("schema"), "pgl-vectors/params/v2_key28/v1");
    assert_eq!(root.u64("radix") as u32, Profile::V2_RADIX7_KEY28.digit_radix());
    assert_eq!(root.u64("field_digits") as usize, Profile::V2_RADIX7_KEY28.field_digits());
    assert_eq!(root.u64("nc_b") as u32, Profile::V2_RADIX7_KEY28.nc_b);
    assert_eq!(root.u64("T_op"), Profile::V2_RADIX7_KEY28.op_bound);
    assert_eq!(root.u64("nonce_bits") as u32, BoundedNonceProfile::V2_T27_B8.nonce_bits);

    let ccs = empty_lane_ccs(Profile::KEY28_LOG_ELEMENTS as usize);
    let shape = StepShape::new(ccs.summary(), &Profile::V2_RADIX7_KEY28).expect("v2Key28 shape");
    assert_eq!(shape.param_words().as_slice(), root.words("words").as_slice());
    assert_eq!(shape.norm_bound(shape.max_folds()), root.u64("gamma_inf"));
    assert_eq!(shape.norm_bound(64), 24_576);

    let tags = StackTags::record(&shape, LaneProtocol::V1);
    let sizes = root.sub("sizes");
    assert_eq!((tags.proof_words() * 8) as u64, sizes.u64("proof_bytes"));

    let ternary = StepShape::new(ccs.summary(), &Profile::V2_TERNARY_KEY28).expect("ternary shape");
    assert_eq!(ternary.norm_bound(64), 8_192);
    assert_eq!(ternary.digit_radix(), 3);
}

#[test]
fn lane_fs_key28_vectors_match_lean_byte_for_byte() {
    let root = Case(load_json("lane_fs_key28/radix7_step.json"));
    assert_eq!(root.str("schema"), "pgl-vectors/lane_fs_key28/radix7_step/v1");

    // 1. All 8 balanced base-7 encoding/decoding cases.
    let layout = Layout::from_spans_radix(2, 1, 23, 7, 2, &[]).expect("single-column base-7 layout");
    for (idx, case) in root.list("radix7_encode_cases").iter().enumerate() {
        let value = Fq::from_canonical(case.u64("value")).expect("canonical value");
        let expected_digits: Vec<i64> = case.0["digits"]
            .as_array()
            .expect("digits array")
            .iter()
            .map(|v| v.as_i64().expect("signed digit"))
            .collect();
        assert_eq!(expected_digits.len(), 23);

        let mut c = value.centre();
        let mut step_digits = Vec::with_capacity(23);
        for _ in 0..23 {
            step_digits.push(balanced_step::<7>(&mut c));
        }
        assert_eq!(c, 0, "radix7_encode[{idx}] must exhaust centred value in 23 digits");
        assert_eq!(step_digits, expected_digits, "radix7_encode[{idx}] balanced_step");

        let (secret_digits, outside) = Secret::new(value).lane_digits_radix(23, 7);
        assert_eq!(outside.declassify(Reason::Export), Fq::ZERO);
        let actual_digits: Vec<i64> = secret_digits[..23]
            .iter()
            .map(|d| d.declassify(Reason::Export).centre())
            .collect();
        assert_eq!(actual_digits, expected_digits, "radix7_encode[{idx}] Secret::lane_digits_radix");

        let mut coeffs = [Fq::ZERO; D];
        for (i, &d) in actual_digits.iter().enumerate() {
            coeffs[i] = Fq::from_i64(d);
        }
        let decoded = layout.decode(&[Rq::from_coeffs(coeffs)]);
        assert_eq!(decoded[1].get(), case.u64("decoded"), "radix7_encode[{idx}] decode");
    }

    // 2. All 9 degree-7 NC polynomial evaluations.
    for case in root.list("nc_poly_cases") {
        let w = case.0["w"].as_i64().expect("w");
        let got = nc7(E::from_base(Fq::from_i64(w)));
        assert_eq!(got.im, Fq::ZERO);
        assert_eq!(got.re.get(), case.u64("evaluation"), "nc7({w})");
    }

    // 3. Step and accumulator tags for v1, toy, and key28.
    let step_tags = root.sub("step_tags");
    for (name, profile) in [
        ("v1", Profile::V1),
        ("toy", Profile::V2_RADIX7_KEY28),
        ("key28", Profile::V2_RADIX7_KEY28),
    ] {
        let entry = step_tags.sub(name);
        let log_m = entry.u64("log_m") as usize;
        let ccs = empty_lane_ccs(log_m);
        let shape = StepShape::new(ccs.summary(), &profile).expect("shape");
        assert_eq!(shape.param_words().as_slice(), entry.words("words").as_slice(), "{name} words");
        let tags = StackTags::record(&shape, LaneProtocol::V1);
        assert_eq!(
            [tags.step().0[0].get(), tags.step().0[1].get()].as_slice(),
            entry.words("step_tag").as_slice(),
            "{name} step_tag"
        );
        assert_eq!(
            [tags.acc().0[0].get(), tags.acc().0[1].get()].as_slice(),
            entry.words("acc_tag").as_slice(),
            "{name} acc_tag"
        );
    }

    // 4. All 5 isolated negative reject cases.
    let rejects = root.list("reject_cases");
    assert_eq!(rejects.len(), 5);
    let key28_step_tag = step_tags.sub("key28").words("step_tag");
    for case in rejects {
        match case.str("name") {
            "digit_plus4_rejected" | "digit_minus4_rejected" => {
                let w = case.0["w"].as_i64().expect("w");
                let got = nc7(E::from_base(Fq::from_i64(w)));
                assert_ne!(got, E::ZERO);
                assert_eq!(got.re.get(), case.u64("evaluation"));
            }
            "bad_kappa_in_acc" => {
                let expected_k = case.u64("expected") as usize;
                let actual_k = case.u64("actual") as usize;
                assert_ne!(expected_k, actual_k);
                let ccs = empty_lane_ccs(2);
                let shape = StepShape::new(ccs.summary(), &Profile::V2_RADIX7_KEY28).expect("shape");
                let mut acc = LaneAccInstance::zero(&shape);
                assert!(acc.fits(&shape));
                let mut bad_cm = acc.cm().to_vec();
                bad_cm.resize(actual_k, Rq::ZERO);
                acc = LaneAccInstance::new(
                    bad_cm,
                    acc.r().to_vec(),
                    acc.generators().clone(),
                    acc.y().to_vec(),
                    acc.beta().to_vec(),
                    *acc.e(),
                    *acc.u(),
                );
                assert!(!acc.fits(&shape), "kappa=17 accumulator must fail fits on kappa=16 shape");
            }
            "forged_q15_challenge" => {
                let seed_words = case.words("seed");
                let seed: [Fq; DRAW] =
                    core::array::from_fn(|i| Fq::from_canonical(seed_words[i]).unwrap());
                let nonce = case.u64("nonce");
                let err = bounded_nonce::verify(BoundedNonceProfile::V2_T27_B8, seed, nonce)
                    .expect_err("forged high-norm challenge must fail Q15");
                assert_eq!(
                    err,
                    BoundedNonceReject::SpectralNormExceeded {
                        root: case.u64("root") as usize,
                        eval_sq: case.u64("square"),
                        bound: BoundedNonceProfile::V2_T27_B8.threshold_sq(),
                    }
                );
            }
            "wrong_radix_profile" => {
                let prof = case.sub("profile");
                let ccs = empty_lane_ccs(prof.u64("log_m") as usize);
                let shape = StepShape::new(ccs.summary(), &Profile::V2_TERNARY_KEY28).expect("ternary");
                assert_eq!(shape.param_words().as_slice(), prof.words("words").as_slice());
                let tags = StackTags::record(&shape, LaneProtocol::V1);
                let tag_words = [tags.step().0[0].get(), tags.step().0[1].get()];
                assert_eq!(tag_words.as_slice(), prof.words("step_tag").as_slice());
                assert_ne!(tag_words.as_slice(), key28_step_tag.as_slice());
            }
            other => panic!("unexpected reject case {other}"),
        }
    }

    // Verify REACH7 table covers (q - 1)/2 at 23 digits and misses at 22.
    assert_eq!(REACH7.len(), 23);
    assert!(REACH7[22] < (pgl_arith::Q - 1) / 2);
}

#[test]
fn lane_package_key28_matches_lean_word_for_word() {
    let meta = load_json("lane_package_key28/fprime_key28.json");
    assert_eq!(meta["schema"].as_str(), Some("pgl-vectors/lane_package_key28/fprime_key28/v1"));

    let (ccs, witness, inputs) = circuit_files(&meta);
    let pkg = Package::from_bytes_with_profile(&ccs, &witness, inputs, Profile::V2_RADIX7_KEY28)
        .expect("key28 F' package loads directly without relaid_on");
    circuit_is_leans(&meta, &pkg);

    // Attach the reference chainApp on all-Field spans and compare interface, region.bin, and pp!
    let app = chain::circuit();
    let app_bytes = package_file(&meta, "reference");
    assert_eq!(app.ccs().to_bytes(), app_bytes, "reference chainApp matches app.bin");

    let spans = vec![Span::Field; app.columns() - 9];
    let assembly = LaneAssembly::new(pkg.clone(), app.clone(), &spans).expect("key28 assembly fits");
    let iface = &meta["interface"];
    assert_eq!(assembly.interface().first_row, iface["first_row"].as_u64().unwrap() as usize);
    assert_eq!(assembly.interface().first_column, iface["first_column"].as_u64().unwrap() as usize);
    assert_eq!(assembly.interface().zi_column, iface["zi_column"].as_u64().unwrap() as usize);
    assert_eq!(assembly.layout().radix(), 7);
    assert_eq!(assembly.layout().digits(), 23);

    let seed: [u8; 32] = hex(meta["golden"]["seed"].as_str().unwrap()).try_into().unwrap();
    let key = LaneIvcKey::new(assembly.clone(), seed);
    let pp_bytes: Vec<u8> = key
        .lane_key()
        .pp()
        .words()
        .iter()
        .flat_map(|w| w.get().to_le_bytes())
        .collect();
    assert_eq!(
        pp_bytes.as_slice(),
        hex(meta["golden"]["pp"].as_str().unwrap()).as_slice(),
        "key28 reference pp must match Lean byte-for-byte"
    );

    // Compare assembled block region cell-for-cell against Lean's region.bin.
    let assembled = assembly.to_ccs();
    let first_row = assembly.interface().first_row as u32;
    let mut got_region: Vec<u64> = Vec::new();
    for matrix in assembled.matrices() {
        let tail: Vec<&Cell> = matrix.iter().filter(|c| c.row >= first_row).collect();
        got_region.push(tail.len() as u64);
        for c in tail {
            got_region.push(u64::from(c.row));
            got_region.push(u64::from(c.col));
            got_region.push(c.val.get());
        }
    }
    assert_eq!(got_region, words(&package_file(&meta, "region")), "key28 region matches Lean cell-for-cell");

    // Mixed layout (every 10th own column Field, rest Lane) matches Lean's mixed.pp byte-for-byte.
    let mixed_spans: Vec<Span> = (0..spans.len())
        .map(|i| if i % 10 == 0 { Span::Field } else { Span::Lane })
        .collect();
    let mixed = LaneAssembly::new(pkg, app, &mixed_spans).expect("mixed key28 assembly fits");
    let mixed_key = LaneIvcKey::new(mixed, seed);
    let mixed_pp_bytes: Vec<u8> = mixed_key
        .lane_key()
        .pp()
        .words()
        .iter()
        .flat_map(|w| w.get().to_le_bytes())
        .collect();
    assert_eq!(
        mixed_pp_bytes.as_slice(),
        hex(meta["mixed"]["pp"].as_str().unwrap()).as_slice(),
        "key28 mixed layout pp must match Lean byte-for-byte"
    );
}

/// Build a small 64-element, 64-column radix-7 CCS whose rows hold on `z`, plus an assignment
/// where column 1 holds `z_1` (e.g. `4`, outside `[-3, 3]` for a 1-lane span) while still keeping
/// every CCS row satisfied by compensating column 0.
fn small_radix7_circuit(col1_val: Fq, profile: Profile, radix: u32) -> (Ccs, Layout, Vec<Fq>) {
    let elements = 64usize;
    let cols = 64usize;
    let rows = elements * D;
    let mut z = vec![Fq::ZERO; cols];
    z[0] = Fq::ONE;
    z[1] = col1_val;
    z[2] = Fq::from_i64(2);
    z[3] = Fq::from_i64(-3);
    z[4] = z[1] * z[2];
    // Row 0: z[1] * z[2] - z[4] = 0.
    let m_a = vec![Cell { row: 0, col: 1, val: Fq::ONE }];
    let m_b = vec![Cell { row: 0, col: 2, val: Fq::ONE }];
    let m_c = vec![Cell { row: 0, col: 4, val: Fq::ONE }];
    let m_s = Vec::new();
    let ccs = Ccs::unpadded(rows, cols, vec![m_a, m_b, m_c, m_s], row::terms(), 0).expect("ccs");
    let digits = profile.field_digits();
    // Put column 1 on a 1-lane span (`Span::Lane`) and remaining columns on `Span::Field`.
    let mut spans = vec![Span::Lane];
    spans.extend(vec![Span::Field; cols - 2]);
    let layout = Layout::from_spans_radix(cols, elements, digits, radix, 1, &spans).expect("layout");
    (ccs, layout, z)
}

fn secret_assignment(z: &[Fq]) -> Assignment {
    SecretVec::from_secrets(z.iter().map(|&v| Secret::new(v)).collect())
}

#[test]
fn radix7_multistep_fold_radix_binding_and_digit4_forgery_rejection() {
    let seed = [0x42u8; 32];
    let (ccs, layout7, z_ok) = small_radix7_circuit(Fq::from_i64(-3), Profile::V2_RADIX7_KEY28, 7);

    // Profile radix binding: mismatched radix layouts are refused at setup.
    let layout3 = Layout::from_spans_radix(64, 64, 41, 3, 1, &[Span::Field; 63]).expect("layout3");
    assert_eq!(
        LaneSetup::new(ccs.clone(), layout3.clone(), Profile::V2_RADIX7_KEY28, KeySpec::Seed(seed)).map(drop),
        Err(SetupError::Layout)
    );
    assert_eq!(
        LaneSetup::new(ccs.clone(), layout7.clone(), Profile::V2_TERNARY_KEY28, KeySpec::Seed(seed)).map(drop),
        Err(SetupError::Layout)
    );
    assert_eq!(
        LaneSetup::new(ccs.clone(), layout7.clone(), Profile::V1, KeySpec::Seed(seed)).map(drop),
        Err(SetupError::Layout)
    );

    // Honest 3-step radix-7 folding and final decision.
    let setup = LaneSetup::new(ccs.clone(), layout7.clone(), Profile::V2_RADIX7_KEY28, KeySpec::Seed(seed))
        .expect("radix7 setup");
    let vk: &LaneKey = setup.verifier_key();
    let cpu = Cpu::default();
    let mut run = LaneRunState::initial(&setup, &cpu).expect("initial state");
    let mut acc = LaneAccumulator::initial(vk);
    for step in 0..3u32 {
        let bundle = prove_lane(&setup, &cpu, &mut run, secret_assignment(&z_ok))
            .expect("honest radix7 step");
        let verified = verify_lane(vk, &acc, &[], &bundle).expect("radix7 step verifies");
        assert_eq!(&verified, run.accumulator());
        assert_eq!(run.accumulator().index(), step + 1);
        acc = verified;
    }
    assert!(decide_lane(&setup, &cpu, &run, vk.shape().norm_bound(3)).expect("decide_lane"));

    // Adversarial digit -4 on column 1 (1-lane span, satisfies CCS row 0 since z[4] = (-4)*2 = -8):
    // 1) Honest prover refuses it with RoundSum because NC7(-4) != 0 and outside-span count > 0.
    let (_, _, z_bad) = small_radix7_circuit(Fq::from_i64(-4), Profile::V2_RADIX7_KEY28, 7);
    let mut bad_run = LaneRunState::initial(&setup, &cpu).expect("bad initial");
    assert_eq!(
        prove_lane(&setup, &cpu, &mut bad_run, secret_assignment(&z_bad)).map(drop),
        Err(ProveError::RoundSum)
    );

    // 2) Even if a cheating prover forces round 0's sum via FORGE_ROUND_SUM to emit a forged
    //    transcript for digit -4, the verifier self-check rejects it!
    let forge_res = {
        FORGE_ROUND_SUM.with(|flag| flag.set(true));
        let mut r = LaneRunState::initial(&setup, &cpu).expect("forge initial");
        let res = prove_lane(&setup, &cpu, &mut r, secret_assignment(&z_bad));
        FORGE_ROUND_SUM.with(|flag| flag.set(false));
        res
    };
    assert!(
        matches!(forge_res, Err(ProveError::SelfCheck(_))),
        "forged round-0 sum on digit -4 must be rejected by verifier self-check, got {forge_res:?}"
    );
}

#[cfg(feature = "compress")]
#[test]
fn key19_kappa16_radix7_compression_and_binding_checks() {
    use crate::compress::key::SEED;
    use crate::compress::{
        self, AkitaSetupMode, CompressError, ProverKey, Run, RunWitness, VerificationKey,
    };
    use crate::folding::LaneFresh;

    let (ccs, layout7, z_ok) = small_radix7_circuit(Fq::from_i64(3), Profile::V2_RADIX7_KEY28, 7);
    let setup = LaneSetup::new(ccs, layout7, Profile::V2_RADIX7_KEY28, KeySpec::Seed(SEED))
        .expect("key19 radix7 setup");
    let cpu = Cpu::default();
    let mut run_state = LaneRunState::initial(&setup, &cpu).expect("initial");
    let _ = prove_lane(&setup, &cpu, &mut run_state, secret_assignment(&z_ok)).expect("step 1");
    let (fresh, fresh_cm) = LaneFresh::new(&setup, &cpu, secret_assignment(&z_ok)).expect("fresh");
    let run = Run::of_setup(&setup, 2, run_state.accumulator().instance(), fresh_cm.elements(), &[])
        .expect("run");

    // Commit both Recursive and Direct 512-block (key19) kappa=16 keys.
    let pk_rec = ProverKey::new_with_mode(&SEED, 512, 16, AkitaSetupMode::Recursive).expect("key19 rec");
    let pk_dir = ProverKey::new_with_mode(&SEED, 512, 16, AkitaSetupMode::Direct).expect("key19 dir");
    let vk_rec = pk_rec.verification_key();
    let vk_dir = pk_dir.verification_key();

    // VK2 binds kappa and setup_mode cleanly.
    assert_eq!(&vk_rec.to_bytes()[..16], b"PGL-COMPRESS-VK2");
    assert_eq!(&vk_dir.to_bytes()[..16], b"PGL-COMPRESS-VK2");
    assert_ne!(vk_rec.to_bytes(), vk_dir.to_bytes());
    assert_ne!(vk_rec, vk_dir);
    assert_eq!(vk_rec.kappa(), 16);
    assert_eq!(vk_dir.kappa(), 16);
    assert!(matches!(VerificationKey::from_bytes(&vk_rec.to_bytes()), Err(CompressError::Key(_))));

    // Prove and verify under Recursive key19; refuse under Direct key19 and v1 key20!
    let carried = run_state.claims();
    let proof_rec = compress::prove(
        &pk_rec,
        &[run],
        vec![RunWitness { running: Some((run_state.witness(), carried)), instance: fresh }],
    )
    .expect("radix7 key19 recursive proof");
    compress::verifier::verify(vk_rec, &[run], &proof_rec).expect("radix7 key19 recursive verifies");
    assert!(
        compress::verifier::verify(vk_dir, &[run], &proof_rec).is_err(),
        "recursive VK2 proof must be refused under direct VK2"
    );

    let vk_v1 = VerificationKey::new(&SEED, 512).expect("v1 key20");
    assert_eq!(
        compress::verifier::verify(&vk_v1, &[run], &proof_rec),
        Err(CompressError::Statement("the run's key does not have 17 rows")),
        "kappa=16 run must be refused under v1 kappa=17 key"
    );

    // Prove and verify under Direct key19; refuse under Recursive key19!
    let (fresh2, _) = LaneFresh::new(&setup, &cpu, secret_assignment(&z_ok)).expect("fresh2");
    let proof_dir = compress::prove(
        &pk_dir,
        &[run],
        vec![RunWitness { running: Some((run_state.witness(), carried)), instance: fresh2 }],
    )
    .expect("radix7 key19 direct proof");
    compress::verifier::verify(vk_dir, &[run], &proof_dir).expect("radix7 key19 direct verifies");
    assert!(
        compress::verifier::verify(vk_rec, &[run], &proof_dir).is_err(),
        "direct VK2 proof must be refused under recursive VK2"
    );
}

#[cfg(feature = "compress")]
fn run_key28_radix7_4x2_bench(mode: crate::compress::AkitaSetupMode) {
    use std::time::Instant;

    use crate::compress::key::SEED;
    use crate::compress::{self, ProverKey, Run, RunWitness};
    use crate::folding::LaneFresh;

    let meta = load_json("lane_package_key28/fprime_key28.json");
    let (ccs_bytes, witness_bytes, inputs) = circuit_files(&meta);
    let pkg = Package::from_bytes_with_profile(&ccs_bytes, &witness_bytes, inputs, Profile::V2_RADIX7_KEY28)
        .expect("load Lean key28 F' package");
    let app = chain::circuit();
    let spans = vec![Span::Field; app.columns() - 9];
    let assembly = LaneAssembly::new(pkg, app, &spans).expect("assemble key28");

    // Golden base-step assignment from Lean's key28 F' package (real 97,777-column witness!).
    let golden_z: Vec<Fq> = words(&package_file(&meta, "assignment"))
        .into_iter()
        .map(|w| Fq::from_canonical(w).expect("canonical"))
        .collect();

    let blocks = 1usize << Profile::KEY28_LOG_ELEMENTS;
    let t_key = Instant::now();
    let (pk, shared) = ProverKey::new_with_shared_key_and_mode(&SEED, blocks, 16, mode)
        .expect("commit key28");
    let key_s = t_key.elapsed().as_secs_f64();

    let mut setup = LaneSetup::new(
        assembly.to_ccs(),
        assembly.layout().clone(),
        Profile::V2_RADIX7_KEY28,
        KeySpec::Seed(SEED),
    )
    .expect("key28 setup");
    assert!(setup.share_commitment_key(&shared), "key28 setup must share Akita commitment key");
    let cpu = Cpu::default();

    // Prepare 4 two-step runs (each has 1 folded step + 1 fresh step).
    let t_steps = Instant::now();
    let mut states = Vec::with_capacity(4);
    let mut fresh_cms = Vec::with_capacity(4);
    let mut fresh_pubs = Vec::with_capacity(4);
    let mut fresh_insts = Vec::with_capacity(4);
    for _ in 0..4 {
        let mut st = LaneRunState::initial(&setup, &cpu).expect("initial");
        let _ = prove_lane(&setup, &cpu, &mut st, secret_assignment(&golden_z))
            .expect("step 1");
        let (fresh, cm) = LaneFresh::new(&setup, &cpu, secret_assignment(&golden_z))
            .expect("fresh");
        fresh_pubs.push(fresh.public().to_vec());
        fresh_cms.push(cm);
        fresh_insts.push(fresh);
        states.push(st);
    }
    let steps_s = t_steps.elapsed().as_secs_f64();

    let runs: Vec<Run<'_>> = (0..4)
        .map(|i| {
            Run::of_setup(
                &setup,
                2,
                states[i].accumulator().instance(),
                fresh_cms[i].elements(),
                &fresh_pubs[i],
            )
            .expect("run")
        })
        .collect();
    let witnesses: Vec<RunWitness<'_>> = states
        .iter()
        .zip(fresh_insts)
        .map(|(st, inst)| RunWitness {
            running: Some((st.witness(), st.claims())),
            instance: inst,
        })
        .collect();

    let t_prove = Instant::now();
    let proof = compress::prove(&pk, &runs, witnesses).expect("key28 4x2 prove");
    let prove_s = t_prove.elapsed().as_secs_f64();

    let t_verify = Instant::now();
    compress::verify(pk.verification_key(), &runs, &proof).expect("key28 4x2 verify");
    let verify_s = t_verify.elapsed().as_secs_f64();

    let vk_bytes = pk.verification_key().to_bytes();
    assert_eq!(&vk_bytes[..16], b"PGL-COMPRESS-VK2");
    let proof_bytes = proof.witness_commitment.len()
        + proof.inverse_commitment.len()
        + proof.opening.len()
        + proof.rounds.len() * 64
        + proof.key_rounds.len() * 48
        + proof.fresh.iter().map(|r| r.iter().map(|c| c.len() * 16).sum::<usize>()).sum::<usize>()
        + proof.named.iter().map(|n| (1 + n.eval_a.len()) * D * 16).sum::<usize>();
    std::eprintln!(
        "KEY28_RADIX7_4x2 mode={mode:?} key_s={key_s:.3} steps_s={steps_s:.3} prove_s={prove_s:.3} verify_s={verify_s:.3} arg_bytes={proof_bytes} vk_bytes={}",
        vk_bytes.len()
    );
}

#[cfg(feature = "compress")]
#[test]
#[ignore = "full key28 4x2 Recursive compression benchmark; run in release with --test-threads=1"]
fn compress_key28_radix7_4x2_recursive_bench() {
    run_key28_radix7_4x2_bench(crate::compress::AkitaSetupMode::Recursive);
}

#[cfg(feature = "compress")]
#[test]
#[ignore = "full key28 4x2 Direct compression benchmark; run in release with --test-threads=1"]
fn compress_key28_radix7_4x2_direct_bench() {
    run_key28_radix7_4x2_bench(crate::compress::AkitaSetupMode::Direct);
}
