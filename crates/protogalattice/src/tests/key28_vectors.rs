//! Byte-exact conformance against Lean's `key28` balanced radix-7 vectors:
//! - `vectors/params/v2_key28.json` (`Spec/Parameters/V2Key28.lean`, `Proofs/Parameters/Adps16Gate.lean`)
//! - `vectors/lane_fs_key28/radix7_step.json` (`Proofs/FPrime/Key28Verifier.lean`, `Proofs/IVC/Scheme/V2Key28.lean`)
//! - `vectors/lane_package_key28/` (`Proofs/FPrime/V2Key28.lean`, `Implementation/Export/Circuits/LanePackageKey28Vectors.lean`)
//!
//! Also covers real `LaneIvc` base/multi-step recursion on Lean's `key28` `F'` package,
//! bounded-nonce Q15 step verification, adversarial `±4` digit rejection, and `key19` `κ = 16`
//! compression / `VK2` checks.

use std::format;
use std::vec;
use std::vec::Vec;

use pgl_arith::{D, E, Fq, Rq};
use pgl_hash::bounded_nonce::BoundedNonceProfile;
use pgl_testvec::{Case, circuit_files, load_json, package_file};

use super::package::{circuit_is_leans, hex, words};
use crate::circuit::apps::chain;
use crate::circuit::ccs::shape::{Profile, StepShape};
use crate::circuit::ccs::{Ccs, Cell, row};
use crate::circuit::fprime::assembly::LaneAssembly;
use crate::circuit::fprime::package::{Package, PackageError};
use crate::LayoutError;
use crate::folding::transcript::bundle::{Commitment, Reject};
use crate::folding::{
    LaneAccInstance, LaneAccumulator, LaneBundle, LaneKey, LaneProtocol, LaneRunState, LaneSetup,
    Layout, Span, StackTags, decide_lane, prove_lane, verify_lane,
};
use crate::lifecycle::{LaneIvc, LaneIvcKey};
use crate::support::backend::{
    Assignment, Cpu, REACH7, Reason, Secret, SecretVec, nc7, septenary_step,
};
use crate::support::commitment::{KeySpec, PpDigest, SetupError};
use crate::support::prover::ProveError;
use crate::support::sumcheck::FORGE_ROUND_SUM;
use crate::support::wire::FormatError;

fn empty_lane_ccs(log_m: usize) -> Ccs {
    let rows = 1usize << (6 + log_m);
    let cols = 1usize << 4;
    let mats = vec![Vec::new(); row::MATRICES];
    Ccs::unpadded(rows, cols, mats, row::terms(), 4).expect("empty lane CCS")
}

fn words_to_proof_bytes(proof_words: &[u64], nonces: &[u64]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity((proof_words.len() + nonces.len()) * 8);
    for &w in proof_words.iter().chain(nonces) {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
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

    // Unsupported radices are refused by Layout constructors.
    assert_eq!(Layout::new_radix(4, 5, &[Vec::new()]), Err(LayoutError::Radix(5)));
    assert_eq!(Layout::from_spans_radix(16, 4, 23, 5, 1, &[]), Err(LayoutError::Radix(5)));
}

#[test]
fn lane_fs_key28_vectors_match_lean_byte_for_byte() {
    let root = Case(load_json("lane_fs_key28/radix7_step.json"));
    assert_eq!(root.str("schema"), "pgl-vectors/lane_fs_key28/radix7_step/v2");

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
            step_digits.push(septenary_step(&mut c));
        }
        assert_eq!(c, 0, "radix7_encode[{idx}] must exhaust centred value in 23 digits");
        assert_eq!(step_digits, expected_digits, "radix7_encode[{idx}] septenary_step");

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

    // 4. Concrete honest toy step verified through production `verify_lane` (with DR-041 nonces!).
    let honest = root.sub("honest_step");
    let stmt = honest.sub("statement");
    let pp_words = stmt.words("pp");
    let pp = PpDigest::from_words(core::array::from_fn(|i| Fq::from_canonical(pp_words[i]).unwrap()));
    let toy_ccs = empty_lane_ccs(2);
    let toy_key = LaneKey::new(toy_ccs.summary().clone(), &Profile::V2_RADIX7_KEY28, pp)
        .expect("toy key28 verifier key");
    let state_words: Vec<Fq> = stmt
        .words("state")
        .into_iter()
        .map(|w| Fq::from_canonical(w).unwrap())
        .collect();
    let (in_state, out_state) = state_words.split_at(4);
    let fresh_cm = Commitment::new(&toy_key, vec![Rq::ZERO; 16]).expect("zero fresh cm");
    let honest_proof_words = honest.words("proof_words");
    let honest_nonces = honest.words("nonces");
    let honest_bundle = LaneBundle::new(
        out_state.to_vec(),
        fresh_cm.clone(),
        words_to_proof_bytes(&honest_proof_words, &honest_nonces),
    );
    let init_acc = LaneAccumulator::initial(&toy_key);
    assert_eq!(
        init_acc.words().iter().map(|w| w.get()).collect::<Vec<_>>(),
        honest.words("acc"),
        "toy initial accumulator words"
    );
    let next_acc = verify_lane(&toy_key, &init_acc, in_state, &honest_bundle)
        .expect("honest bounded-nonce radix-7 step must verify");
    assert_eq!(
        next_acc.words().iter().map(|w| w.get()).collect::<Vec<_>>(),
        honest.words("expected_next_acc"),
        "honest bounded-nonce next accumulator must match Lean word-for-word"
    );

    // 5. All 6 isolated single-check rejections against production `verify_lane`.
    let rejects = root.list("reject_cases");
    assert_eq!(rejects.len(), 6);
    for case in rejects {
        match case.str("name") {
            "nonce_out_of_range" => {
                let bad_bundle = LaneBundle::new(
                    out_state.to_vec(),
                    fresh_cm.clone(),
                    words_to_proof_bytes(&case.words("proof_words"), &case.words("nonces")),
                );
                assert_eq!(
                    verify_lane(&toy_key, &init_acc, in_state, &bad_bundle),
                    Err(Reject::FinalCheck),
                    "nonce >= 2^8 must be rejected by verify_lane"
                );
            }
            "forged_q15_challenge" => {
                let bad_bundle = LaneBundle::new(
                    out_state.to_vec(),
                    fresh_cm.clone(),
                    words_to_proof_bytes(&case.words("proof_words"), &case.words("nonces")),
                );
                assert_eq!(
                    verify_lane(&toy_key, &init_acc, in_state, &bad_bundle),
                    Err(Reject::FinalCheck),
                    "valid-range nonce failing Q15 must be rejected by verify_lane"
                );
            }
            "bad_kappa_in_acc" => {
                let actual_k = case.u64("actual") as usize;
                assert_eq!(actual_k, 17);
                let mut bad_cm = init_acc.instance().cm().to_vec();
                bad_cm.resize(actual_k, Rq::ZERO);
                let bad_inst = LaneAccInstance::new(
                    bad_cm,
                    init_acc.instance().r().to_vec(),
                    init_acc.instance().generators().clone(),
                    init_acc.instance().y().to_vec(),
                    init_acc.instance().beta().to_vec(),
                    *init_acc.instance().e(),
                    *init_acc.instance().u(),
                );
                assert!(!bad_inst.fits(toy_key.shape()), "kappa=17 accumulator must fail fits on kappa=16 shape");
                let wrong_key = LaneKey::new(
                    toy_ccs.summary().clone(),
                    &Profile::V2_RADIX7_KEY28.with_kappa(actual_k as u32),
                    pp,
                )
                .expect("kappa=17 key");
                let wrong_acc = LaneAccumulator::initial(&wrong_key);
                assert_eq!(
                    wrong_acc.words().iter().map(|w| w.get()).collect::<Vec<_>>(),
                    case.words("acc"),
                );
                assert_eq!(
                    verify_lane(&toy_key, &wrong_acc, in_state, &honest_bundle),
                    Err(Reject::AccumulatorShape),
                    "kappa=17 accumulator must be rejected by kappa=16 verify_lane"
                );
            }
            "wrong_radix_profile" => {
                let prof = case.sub("profile");
                let ternary_key = LaneKey::new(
                    empty_lane_ccs(prof.u64("log_m") as usize).summary().clone(),
                    &Profile::V2_TERNARY_KEY28,
                    pp,
                )
                .expect("ternary key");
                assert_eq!(ternary_key.shape().param_words().as_slice(), prof.words("words").as_slice());
                assert_eq!(
                    [ternary_key.tags().step().0[0].get(), ternary_key.tags().step().0[1].get()].as_slice(),
                    prof.words("step_tag").as_slice(),
                );
                assert_ne!(ternary_key.tags().step(), toy_key.tags().step());
                assert_eq!(
                    verify_lane(&ternary_key, &init_acc, in_state, &honest_bundle),
                    Err(Reject::ForeignAccumulator),
                    "radix-7 accumulator/proof must be rejected under ternary key"
                );
            }
            "digit_plus4_rejected" | "digit_minus4_rejected" => {
                let w = case.0["w"].as_i64().expect("w");
                let got = nc7(E::from_base(Fq::from_i64(w)));
                assert_ne!(got, E::ZERO);
                assert_eq!(got.re.get(), case.u64("evaluation"));
                let bad_bundle = LaneBundle::new(
                    out_state.to_vec(),
                    fresh_cm.clone(),
                    words_to_proof_bytes(&case.words("proof_words"), &case.words("nonces")),
                );
                assert_eq!(
                    verify_lane(&toy_key, &init_acc, in_state, &bad_bundle),
                    Err(Reject::FinalCheck),
                    "NC7({w}) != 0 forged proof must be rejected by verify_lane"
                );
            }
            other => panic!("unexpected reject case {other}"),
        }
    }

    // Verify REACH7 table covers (q - 1)/2 at 23 digits and misses at 22, and that branchless
    // `septenary_step` matches reference Euclidean balanced division across all critical boundaries.
    assert_eq!(REACH7.len(), 23);
    assert!(REACH7[22] < (pgl_arith::Q - 1) / 2);
    let max_c = ((pgl_arith::Q - 1) / 2) as i64;
    let mut probe_values: Vec<i64> = (-500..=500).collect();
    for &r in &REACH7 {
        let r = r as i64;
        for delta in -2..=2i64 {
            if let Some(v) = r.checked_add(delta)
                && v.abs() <= max_c
            {
                probe_values.push(v);
                probe_values.push(-v);
            }
        }
    }
    for delta in 0..=16i64 {
        probe_values.push(max_c - delta);
        probe_values.push(-(max_c - delta));
    }
    for orig in probe_values {
        let mut c = orig;
        let d = septenary_step(&mut c);
        assert!((-3..=3).contains(&d), "digit out of [-3, 3] for {orig}");
        assert_eq!(7 * c + d, orig, "7 * q + d != orig for {orig}");
    }
    // Unsupported op_bound values must report ShapeError::OpBound specifically.
    for bad_t in [21u64, 42] {
        assert_eq!(
            StepShape::new(toy_ccs.summary(), &Profile::V2_RADIX7_KEY28.with_op_bound(bad_t)),
            Err(crate::circuit::ccs::shape::ShapeError::OpBound(bad_t)),
            "op_bound={bad_t} must be rejected"
        );
    }
}

#[test]
fn lane_package_key28_matches_lean_word_for_word() {
    let meta = load_json("lane_package_key28/fprime_key28.json");
    assert_eq!(meta["schema"].as_str(), Some("pgl-vectors/lane_package_key28/fprime_key28/v1"));

    let (ccs, witness, inputs) = circuit_files(&meta);
    // Invalid and unproved profiles must be rejected at Package::from_bytes_with_profile.
    for bad in [
        Profile::V1,
        Profile { op_bound: 42, ..Profile::V2_RADIX7_KEY28 },
        Profile { op_bound: 21, ..Profile::V2_RADIX7_KEY28 },
        Profile { op_bound: 128, ..Profile::V2_RADIX7_KEY28 },
        Profile::V2_TERNARY_KEY28,
        Profile { kappa: 0, ..Profile::V2_RADIX7_KEY28 },
        Profile { kappa: 18, ..Profile::V2_RADIX7_KEY28 },
        Profile { nc_b: 3, ..Profile::V2_RADIX7_KEY28 },
        Profile { max_folds: 0, ..Profile::V2_RADIX7_KEY28 },
    ] {
        assert!(
            matches!(
                Package::from_bytes_with_profile(&ccs, &witness, inputs, bad),
                Err(PackageError::Profile(_))
            ),
            "invalid profile {bad:?} must be refused by Package::from_bytes_with_profile"
        );
    }

    // Loading a v1 F' package under Profile::V2_RADIX7_KEY28 must also be refused, while Profile::V1 succeeds.
    let v1_meta = load_json("lane_package/fprime_v1.json");
    let (v1_ccs, v1_witness, v1_inputs) = circuit_files(&v1_meta);
    assert!(
        matches!(
            Package::from_bytes_with_profile(&v1_ccs, &v1_witness, v1_inputs, Profile::V2_RADIX7_KEY28),
            Err(PackageError::Profile(_))
        ),
        "v1 F' package must be refused under Profile::V2_RADIX7_KEY28"
    );
    let v1_pkg = Package::from_bytes_with_profile(&v1_ccs, &v1_witness, v1_inputs, Profile::V1)
        .expect("v1 F' package must load under Profile::V1");
    assert_eq!(v1_pkg.profile(), Profile::V1);

    let pkg = Package::from_bytes_with_profile(&ccs, &witness, inputs, Profile::V2_RADIX7_KEY28)
        .expect("key28 F' package loads directly");
    assert_eq!(pkg.profile(), Profile::V2_RADIX7_KEY28);
    assert!(
        matches!(
            Package::from_bytes_with_profile(&ccs, &witness, inputs - 1, Profile::V2_RADIX7_KEY28),
            Err(PackageError::Inputs { want, got }) if want == inputs && got == inputs - 1
        ),
        "mismatched input width must be refused by Package::from_bytes_with_profile"
    );
    circuit_is_leans(&meta, &pkg);

    // Attach the reference chainApp on all-Field spans and compare interface, region.bin, and pp.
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
    assert_eq!(key.lane_key().proof_len(), 5_856, "key28 proof is 728 step words + 4 nonce words");

    // LaneKey wire codec must preserve op_bound = 27 losslessly for both protocols (version 3
    // for V1, version 4 for CompactV2), reject downgrades, and reject cross-protocol decoding.
    let key_bytes = key.lane_key().to_bytes();
    assert_eq!(&key_bytes[..5], b"PGL\x0b\x03", "V1 bounded-nonce LaneKey uses wire version 3");
    let decoded_key = LaneKey::from_bytes(&key_bytes).expect("key28 LaneKey round-trips");
    assert_eq!(&decoded_key, key.lane_key());
    assert_eq!(decoded_key.shape().profile(), Profile::V2_RADIX7_KEY28);
    assert_eq!(decoded_key.proof_len(), 5_856);
    assert_eq!(
        LaneKey::from_protocol_bytes(LaneProtocol::CompactV2, &key_bytes),
        Err(FormatError::Version(3)),
        "CompactV2 decoder must reject V1 bounded-nonce LaneKey"
    );
    let compact_key = LaneKey::new_for_protocol(
        key.lane_key().summary().clone(),
        &Profile::V2_RADIX7_KEY28,
        key.lane_key().pp(),
        LaneProtocol::CompactV2,
    )
    .expect("CompactV2 bounded-nonce LaneKey");
    let compact_bytes = compact_key.to_bytes();
    assert_eq!(&compact_bytes[..5], b"PGL\x0b\x04", "CompactV2 bounded-nonce LaneKey uses wire version 4");
    assert_eq!(
        LaneKey::from_protocol_bytes(LaneProtocol::CompactV2, &compact_bytes),
        Ok(compact_key),
        "CompactV2 bounded-nonce LaneKey must round-trip under CompactV2"
    );
    assert_eq!(
        LaneKey::from_bytes(&compact_bytes),
        Err(FormatError::Version(4)),
        "V1 decoder must reject CompactV2 bounded-nonce LaneKey"
    );
    // Tampering version-3/4 op_bound to 128 (non-canonical) or 42 (unsupported) must fail.
    for bad_op in [128u64, 42u64] {
        let mut bad_bytes = key_bytes.clone();
        bad_bytes[5 + 12..5 + 20].copy_from_slice(&bad_op.to_le_bytes());
        assert_eq!(LaneKey::from_bytes(&bad_bytes), Err(FormatError::Invalid));
        let mut bad_compact = compact_bytes.clone();
        bad_compact[5 + 12..5 + 20].copy_from_slice(&bad_op.to_le_bytes());
        assert_eq!(
            LaneKey::from_protocol_bytes(LaneProtocol::CompactV2, &bad_compact),
            Err(FormatError::Invalid)
        );
    }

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

    // Run REAL LaneIvc::start + step 0 on Lean's 3,701-input key28 F' package and assert
    // the produced assignment matches Lean's assignment.bin word-for-word (including nonces [0, 0, 0, 0])!
    let setup = key.prover_setup();
    let cpu = Cpu::default();
    let z0: Vec<Fq> = meta["golden"]["z0"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| Fq::from_canonical(s.as_str().unwrap().parse().unwrap()).unwrap())
        .collect();
    let z1: Vec<Fq> = meta["golden"]["z1"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| Fq::from_canonical(s.as_str().unwrap().parse().unwrap()).unwrap())
        .collect();
    let mut ivc = LaneIvc::start(&assembly, &setup, &cpu, &z0).expect("key28 LaneIvc::start accepts 3,701 inputs");
    ivc.step(&[]).expect("key28 base step succeeds");
    assert_eq!(ivc.state(), &z1[..], "key28 base step next state matches Lean");
    let got_assignment: Vec<u64> = ivc
        .last_assignment()
        .expect("base assignment")
        .declassify(Reason::Export)
        .into_iter()
        .map(|w| w.get())
        .collect();
    assert_eq!(
        got_assignment,
        words(&package_file(&meta, "assignment")),
        "key28 LaneIvc base-step assignment matches Lean's assignment.bin word-for-word"
    );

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
    let m_a = vec![Cell { row: 0, col: 1, val: Fq::ONE }];
    let m_b = vec![Cell { row: 0, col: 2, val: Fq::ONE }];
    let m_c = vec![Cell { row: 0, col: 4, val: Fq::ONE }];
    let m_s = Vec::new();
    let ccs = Ccs::unpadded(rows, cols, vec![m_a, m_b, m_c, m_s], row::terms(), 0).expect("ccs");
    let digits = profile.field_digits();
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

    // Honest 3-step radix-7 folding with bounded-nonce Q15 challenges and final decision.
    let setup = LaneSetup::new(ccs.clone(), layout7.clone(), Profile::V2_RADIX7_KEY28, KeySpec::Seed(seed))
        .expect("radix7 setup");
    let vk: &LaneKey = setup.verifier_key();
    let cpu = Cpu::default();
    let mut run = LaneRunState::initial(&setup, &cpu).expect("initial state");
    let mut acc = LaneAccumulator::initial(vk);
    for step in 0..3u32 {
        let bundle = prove_lane(&setup, &cpu, &mut run, secret_assignment(&z_ok))
            .expect("honest radix7 step");
        assert_eq!(bundle.proof().len(), vk.proof_len());
        // Tampering any of the 4 trailing nonce words to 256 (>= 2^8) must fail verify_lane.
        let mut tampered_bytes = bundle.proof().to_vec();
        let n = tampered_bytes.len();
        tampered_bytes[n - 8..n].copy_from_slice(&256u64.to_le_bytes());
        let tampered = LaneBundle::new(bundle.output_state().to_vec(), bundle.fresh().clone(), tampered_bytes);
        assert_eq!(verify_lane(vk, &acc, &[], &tampered), Err(Reject::FinalCheck));

        let verified = verify_lane(vk, &acc, &[], &bundle).expect("radix7 step verifies");
        assert_eq!(&verified, run.accumulator());
        assert_eq!(run.accumulator().index(), step + 1);
        acc = verified;
    }
    assert!(decide_lane(&setup, &cpu, &run, vk.shape().norm_bound(3)).expect("decide_lane"));

    // Out-of-span digit -4 on column 1: honest prover refuses with RoundSum, and forcing
    // round 0's sum via FORGE_ROUND_SUM is caught by verify_lane self-check.
    let (_, _, z_bad) = small_radix7_circuit(Fq::from_i64(-4), Profile::V2_RADIX7_KEY28, 7);
    let mut bad_run = LaneRunState::initial(&setup, &cpu).expect("bad initial");
    assert_eq!(
        prove_lane(&setup, &cpu, &mut bad_run, secret_assignment(&z_bad)).map(drop),
        Err(ProveError::RoundSum)
    );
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

    let pk_rec = ProverKey::new_with_mode(&SEED, 512, 16, AkitaSetupMode::Recursive).expect("key19 rec");
    let pk_dir = ProverKey::new_with_mode(&SEED, 512, 16, AkitaSetupMode::Direct).expect("key19 dir");
    let vk_rec = pk_rec.verification_key();
    let vk_dir = pk_dir.verification_key();

    assert_eq!(&vk_rec.to_bytes()[..16], b"PGL-COMPRESS-VK2");
    assert_eq!(&vk_dir.to_bytes()[..16], b"PGL-COMPRESS-VK2");
    assert_ne!(vk_rec.to_bytes(), vk_dir.to_bytes());
    assert_ne!(vk_rec, vk_dir);
    assert_eq!(vk_rec.kappa(), 16);
    assert_eq!(vk_dir.kappa(), 16);
    assert_eq!(VerificationKey::from_bytes(&vk_rec.to_bytes()), Ok(vk_rec.clone()));
    assert_eq!(VerificationKey::from_bytes(&vk_dir.to_bytes()), Ok(vk_dir.clone()));
    assert_eq!(VerificationKey::new_with_mode(&SEED, 512, 16, AkitaSetupMode::Recursive), Ok(vk_rec.clone()));
    assert_eq!(VerificationKey::new_with_mode(&SEED, 512, 16, AkitaSetupMode::Direct), Ok(vk_dir.clone()));
    let mut bad_mode = vk_rec.to_bytes();
    bad_mode[16 + 8 + 8] = 2; // invalid setup_mode byte
    assert!(matches!(VerificationKey::from_bytes(&bad_mode), Err(CompressError::Key(_))));
    let mut bad_kappa = vk_rec.to_bytes();
    bad_kappa[16 + 8] ^= 1; // mismatched kappa byte
    assert!(matches!(VerificationKey::from_bytes(&bad_kappa), Err(CompressError::Key(_))));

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
    use crate::compress::{AkitaSetupMode, ProverKey};
    use crate::lifecycle::{RunStatement, compress_lane_ivc, verify_lane_ivc_compressed_key28};

    let meta = load_json("lane_package_key28/fprime_key28.json");
    let (ccs_bytes, witness_bytes, inputs) = circuit_files(&meta);
    let pkg = Package::from_bytes_with_profile(&ccs_bytes, &witness_bytes, inputs, Profile::V2_RADIX7_KEY28)
        .expect("load Lean key28 F' package");
    let app = chain::circuit();
    let spans = vec![Span::Field; app.columns() - 9];
    let assembly = LaneAssembly::new(pkg, app, &spans).expect("assemble key28");

    let blocks = 1usize << Profile::KEY28_LOG_ELEMENTS;
    let t_key = Instant::now();
    let (pk, shared) = ProverKey::new_with_shared_key_and_mode(&SEED, blocks, 16, mode)
        .expect("commit key28");
    let key_s = t_key.elapsed().as_secs_f64();

    let ivc_key = LaneIvcKey::new(assembly.clone(), SEED);
    let mut setup = ivc_key.prover_setup();
    assert!(setup.share_commitment_key(&shared), "key28 setup must share Akita commitment key");
    let cpu = Cpu::default();

    // Run 4 real two-step LaneIvc runs on Lean's key28 F' package (step 0 + recursive step 1
    // verifying the previous bounded-nonce Q15 fold inside F'!).
    let t_steps = Instant::now();
    let mut z0s = Vec::with_capacity(4);
    let mut ivcs = Vec::with_capacity(4);
    for run_idx in 0..4u64 {
        let z0 = [1 + run_idx, 2 + run_idx, 3 + run_idx, 4 + run_idx].map(Fq::reduce);
        let mut ivc = LaneIvc::start(&assembly, &setup, &cpu, &z0).expect("key28 start");
        ivc.step(&[]).expect("step 0 (base)");
        ivc.step(&[]).expect("step 1 (recursive F' with bounded-nonce Q15)");
        z0s.push(z0);
        ivcs.push(ivc);
    }
    let steps_s = t_steps.elapsed().as_secs_f64();

    let pairs: Vec<(&LaneIvcKey, &LaneIvc<'_>)> = ivcs.iter().map(|ivc| (&ivc_key, ivc)).collect();
    let t_prove = Instant::now();
    let proof = compress_lane_ivc(&pk, &pairs).expect("key28 4x2 compress_lane_ivc");
    let prove_s = t_prove.elapsed().as_secs_f64();
    let proof_bytes = proof.to_bytes();

    let statements: Vec<RunStatement<'_>> = ivcs
        .iter()
        .zip(&z0s)
        .map(|(ivc, z0)| RunStatement { key: &ivc_key, steps: ivc.steps(), z0: &z0[..], zn: ivc.state() })
        .collect();
    let t_verify = Instant::now();
    if mode == AkitaSetupMode::Recursive {
        verify_lane_ivc_compressed_key28(pk.verification_key(), &statements, &proof_bytes)
            .expect("key28 4x2 verify_lane_ivc_compressed_key28");
    } else {
        let decoded = crate::lifecycle::CompressedFinalProof::from_bytes(&statements, &proof_bytes)
            .expect("decode direct proof");
        let states: Vec<Vec<Fq>> = statements
            .iter()
            .zip(&decoded.runs)
            .map(|(st, part)| {
                let mut s = part.input_state.clone();
                s.extend(st.key.state_hash(st.steps, st.z0, st.zn, &part.running));
                s
            })
            .collect();
        let runs: Vec<crate::compress::Run<'_>> = statements
            .iter()
            .zip(&decoded.runs)
            .zip(&states)
            .map(|((st, part), state)| {
                let cm = part.fresh.as_ref().map_or(&[][..], |c| c.elements());
                crate::compress::Run::new(st.key, st.steps, &part.running, cm, state).expect("run")
            })
            .collect();
        crate::compress::verifier::verify(pk.verification_key(), &runs, &decoded.argument)
            .expect("key28 4x2 direct verifier");
    }
    let verify_s = t_verify.elapsed().as_secs_f64();

    let vk_bytes = pk.verification_key().to_bytes();
    assert_eq!(&vk_bytes[..16], b"PGL-COMPRESS-VK2");
    std::eprintln!(
        "KEY28_RADIX7_4x2 mode={mode:?} key_s={key_s:.3} steps_s={steps_s:.3} prove_s={prove_s:.3} verify_s={verify_s:.3} total_proof_bytes={} vk_bytes={}",
        proof_bytes.len(),
        vk_bytes.len()
    );
}

#[cfg(feature = "compress")]
#[test]
#[ignore = "full key28 4x2 Recursive LaneIvc compression benchmark; run in release with --test-threads=1"]
fn compress_key28_radix7_4x2_recursive_bench() {
    run_key28_radix7_4x2_bench(crate::compress::AkitaSetupMode::Recursive);
}

#[cfg(feature = "compress")]
#[test]
fn key28_pinned_vk2_round_trips_in_production() {
    use crate::compress::key::SEED;
    use crate::compress::{AkitaSetupMode, CompressError, VerificationKey};

    let blocks = 1usize << Profile::KEY28_LOG_ELEMENTS;
    for mode in [AkitaSetupMode::Recursive, AkitaSetupMode::Direct] {
        let vk = VerificationKey::new_with_mode(&SEED, blocks, 16, mode).expect("pinned key28 vk2");
        let bytes = vk.to_bytes();
        assert_eq!(&bytes[..16], b"PGL-COMPRESS-VK2");
        assert_eq!(vk.blocks(), blocks);
        assert_eq!(vk.kappa(), 16);
        assert_eq!(vk.setup_mode(), mode);
        let decoded = VerificationKey::from_bytes(&bytes).expect("production VK2 round-trip");
        assert_eq!(decoded, vk);
        // Tampering kappa, mode, or length must be refused by production VerificationKey::from_bytes.
        let mut bad_kappa = bytes.clone();
        bad_kappa[16 + 8] ^= 1;
        assert!(matches!(VerificationKey::from_bytes(&bad_kappa), Err(CompressError::Key(_))));
        let mut bad_mode = bytes.clone();
        bad_mode[16 + 8 + 8] ^= 1;
        assert!(matches!(VerificationKey::from_bytes(&bad_mode), Err(CompressError::Key(_))));
        assert!(matches!(
            VerificationKey::from_bytes(&bytes[..bytes.len() - 1]),
            Err(CompressError::Key(_))
        ));
    }
}

#[cfg(feature = "compress")]
#[test]
#[ignore = "full key28 4x2 Direct LaneIvc compression benchmark; run in release with --test-threads=1"]
fn compress_key28_radix7_4x2_direct_bench() {
    run_key28_radix7_4x2_bench(crate::compress::AkitaSetupMode::Direct);
}

#[test]
fn key28_step_json_proves_byte_exact() {
    let root = Case(load_json("lane_fs_key28/radix7_step.json"));
    let p = root.sub("prover_step");
    let app = p.app("ccs");
    let f = |x: u64| Fq::from_canonical(x).expect("canonical field word");
    let matrices = app
        .matrices
        .iter()
        .map(|m| m.iter().map(|c| Cell { row: c.row, col: c.col, val: f(c.val) }).collect())
        .collect();
    let terms = app
        .terms
        .iter()
        .map(|t| crate::circuit::ccs::Term { coeff: f(t.coeff), mats: t.mats.clone() })
        .collect();
    let ccs = Ccs::unpadded(app.rows, app.cols, matrices, terms, app.w).expect("prover_step CCS");
    let spans: Vec<Span> = p.0["spans"]
        .as_array()
        .expect("spans")
        .iter()
        .map(|v| match v.as_str().expect("span") {
            "lane" => Span::Lane,
            "field" => Span::Field,
            other => panic!("unexpected span {other}"),
        })
        .collect();
    let layout = Layout::from_spans_radix(
        app.cols,
        1 << p.u64("log_m"),
        23,
        7,
        p.u64("head") as usize,
        &spans,
    )
    .expect("prover_step layout");
    let seed: [u8; 32] = p.hex("seed").try_into().expect("32-byte seed");
    let setup = LaneSetup::new(ccs, layout, Profile::V2_RADIX7_KEY28, KeySpec::Seed(seed))
        .expect("prover_step setup");
    let key = setup.verifier_key();

    // Check Lean's 4 LaneKey kind-11 versions (v1..v4) byte-for-byte against Rust.
    let codec_cases = root.list("lane_key_codec_cases");
    assert_eq!(codec_cases.len(), 4);
    for case in &codec_cases {
        let bytes = case.hex("hex");
        let protocol = if case.str("protocol") == "compact" {
            LaneProtocol::CompactV2
        } else {
            LaneProtocol::V1
        };
        let other = match protocol {
            LaneProtocol::V1 => LaneProtocol::CompactV2,
            LaneProtocol::CompactV2 => LaneProtocol::V1,
        };
        let decoded = LaneKey::from_protocol_bytes(protocol, &bytes)
            .expect("Lean LaneKey bytes must decode");
        assert_eq!(decoded.to_bytes(), bytes, "LaneKey v{} round-trip", case.u64("version"));
        assert!(
            matches!(LaneKey::from_protocol_bytes(other, &bytes), Err(FormatError::Version(_))),
            "cross-protocol decode must fail for v{}",
            case.u64("version")
        );
        if case.u64("version") == 3 {
            assert_eq!(key.to_bytes(), bytes, "v3 LaneKey must match seeded setup");
        }
    }

    // Check all 12 Lean-emitted kind-11 LaneKey reject vectors fail under both protocols.
    let reject_keys = root.list("lane_key_reject_cases");
    assert_eq!(reject_keys.len(), 12);
    for case in &reject_keys {
        let name = case.str("name");
        let bytes = case.hex("hex");
        for protocol in [LaneProtocol::V1, LaneProtocol::CompactV2] {
            assert!(
                LaneKey::from_protocol_bytes(protocol, &bytes).is_err(),
                "Lean kind-11 reject {name} must fail under {protocol:?}"
            );
        }
    }

    // Check first_round 9-point honest message against Lean's step-1 round-0 message.
    let expected_first_round: Vec<E> = p.0["first_round"]
        .as_array()
        .expect("first_round")
        .iter()
        .map(|pair| {
            let a = pair.as_array().expect("pair");
            E { re: f(a[0].as_u64().expect("re")), im: f(a[1].as_u64().expect("im")) }
        })
        .collect();
    assert_eq!(expected_first_round.len(), 9);

    for threads in [1usize, 3] {
        let cpu = Cpu::default().with_threads(threads);
        let mut run = LaneRunState::initial(&setup, &cpu).expect("initial state");
        for prefix in ["initial_", ""] {
            let z: Vec<Fq> = p.words(&format!("{prefix}z")).into_iter().map(f).collect();
            let bundle = prove_lane(&setup, &cpu, &mut run, secret_assignment(&z))
                .expect("honest radix-7 prove_lane");
            let expected_bytes = words_to_proof_bytes(
                &p.words(&format!("{prefix}proof_words")),
                &p.words(&format!("{prefix}nonces")),
            );
            assert_eq!(
                bundle.proof(),
                expected_bytes.as_slice(),
                "threads={threads} prefix={prefix:?}: proof bytes must match Lean byte-for-byte"
            );
            let acc_words: Vec<u64> = run
                .accumulator()
                .words()
                .iter()
                .map(|w| w.get())
                .collect();
            let expected_acc = if prefix.is_empty() { "expected_next_acc" } else { "acc" };
            assert_eq!(
                acc_words,
                p.words(expected_acc),
                "threads={threads} prefix={prefix:?}: accumulator must match Lean word-for-word"
            );
            if prefix.is_empty() {
                let fresh_words: Vec<u64> = bundle
                    .fresh()
                    .elements()
                    .iter()
                    .flat_map(|r| r.coeffs().iter().map(|c| c.get()))
                    .collect();
                assert_eq!(fresh_words, p.sub("statement").words("fresh"));
                // Also verify step-1 round-0 compressed proof coefficients `[c_0, c_2..=c_8]`
                // recover Lean's 9-point `first_round` evaluations `[P(0)..=P(8)]` identically.
                let proof_words = p.words("proof_words");
                let sent_round0: Vec<E> = (0..8)
                    .map(|i| E { re: f(proof_words[2 * i]), im: f(proof_words[2 * i + 1]) })
                    .collect();
                let c0 = sent_round0[0];
                assert_eq!(c0, expected_first_round[0], "c_0 must equal P(0)");
                let c1 = expected_first_round[1]
                    - c0
                    - sent_round0[1..].iter().copied().fold(E::ZERO, |a, b| a + b);
                let mut coeffs = Vec::with_capacity(9);
                coeffs.push(c0);
                coeffs.push(c1);
                coeffs.extend_from_slice(&sent_round0[1..]);
                for (pt, &expected_eval) in expected_first_round.iter().enumerate() {
                    let x = E::from_base(Fq::reduce(pt as u64));
                    let val = coeffs.iter().rev().fold(E::ZERO, |acc, &c| acc * x + c);
                    assert_eq!(val, expected_eval, "round-0 polynomial must match Lean at point {pt}");
                }
            } else {
                let expected_witness: Vec<u8> = p
                    .words("acc_witness")
                    .into_iter()
                    .flat_map(u64::to_le_bytes)
                    .collect();
                assert_eq!(run.export_witness().expect("export"), expected_witness);
            }
        }
    }
}

#[test]
fn radix7_encode_lane_edge_cases_and_septenary_scaled_match_lean() {
    let root = Case(load_json("lane_fs_key28/radix7_step.json"));
    let edges = root.list("encode_lane_edge_cases");
    assert_eq!(edges.len(), 31);
    let mut outside_count = 0usize;
    for (idx, case) in edges.iter().enumerate() {
        let width = case.u64("width") as usize;
        let value = Fq::from_canonical(case.u64("value")).expect("canonical value");
        let expected_outside = case.u64("outside");
        if expected_outside == 1 {
            outside_count += 1;
        }
        let expected_low: Vec<i64> = case.0["low_digits"]
            .as_array()
            .expect("low_digits")
            .iter()
            .map(|v| v.as_i64().expect("digit"))
            .collect();
        let expected_digits: Vec<i64> = case.0["digits"]
            .as_array()
            .expect("digits")
            .iter()
            .map(|v| v.as_i64().expect("digit"))
            .collect();

        // Check Secret::lane_digits_radix and Secret::outside_span_radix against Lean.
        let (digits, outside) = Secret::new(value).lane_digits_radix(width, 7);
        assert_eq!(outside.declassify(Reason::Export).get(), expected_outside, "edge[{idx}] outside");
        assert_eq!(
            Secret::new(value).outside_span_radix(width, 7).declassify(Reason::Export).get(),
            expected_outside,
            "edge[{idx}] outside_span_radix"
        );
        let got_low: Vec<i64> = digits[..width]
            .iter()
            .map(|d| d.declassify(Reason::Export).centre())
            .collect();
        assert_eq!(got_low, expected_low, "edge[{idx}] low_digits");
        if width == 1 {
            let (single, single_out) = Secret::new(value).single_lane_digit_radix(7);
            assert_eq!(single.declassify(Reason::Export).centre(), expected_low[0]);
            assert_eq!(single_out.declassify(Reason::Export).get(), expected_outside);
        }

        // Check Layout::decode on Lean's exact narrow digits recovers `value`.
        let layout = Layout::from_spans_radix(2, 1, width, 7, 1, &[Span::Field]).expect("layout");
        let mut coeffs = [Fq::ZERO; D];
        for (i, &d) in expected_digits.iter().enumerate() {
            coeffs[i] = Fq::from_i64(d);
        }
        assert_eq!(layout.decode(&[Rq::from_coeffs(coeffs)])[1], value, "edge[{idx}] narrow decode");
    }
    assert_eq!(outside_count, 8, "8 edge cases must trigger outside = 1");

    // Verify SeptenaryScaled accumulator matches exact field arithmetic across all digits [-3, 3].
    let mut witness_ring = [Fq::ZERO; D];
    for (t, slot) in witness_ring.iter_mut().enumerate() {
        *slot = Fq::from_i64((t % 7) as i64 - 3);
    }
    let w_rq = Rq::from_coeffs(witness_ring);
    let scalars = [Fq::ZERO, Fq::ONE, Fq::from_i64(-1), Fq::reduce(0xDEAD_BEEF_CAFE_BABE), Fq::reduce(pgl_arith::Q - 1)];
    let mut scaled_sum = Secret::<crate::support::backend::SeptenaryScaled>::default();
    let operand = <crate::support::backend::SeptenaryScaled as crate::support::backend::ClaimScale>::prepare(&Secret::new(w_rq));
    let mut reference = Rq::ZERO;
    for &c in &scalars {
        <crate::support::backend::SeptenaryScaled as crate::support::backend::ClaimScale>::accumulate(&mut scaled_sum, c, &operand);
        reference += w_rq.scale(c);
    }
    let got = <crate::support::backend::SeptenaryScaled as crate::support::backend::ClaimScale>::finish(&scaled_sum)
        .declassify(Reason::Export);
    assert_eq!(got, reference, "SeptenaryScaled must match exact field linear combination");
}

#[cfg(feature = "compress")]
#[test]
fn compress_verify_rejects_unproved_key28_profiles() {
    use crate::compress::key::SEED;
    use crate::compress::{AkitaSetupMode, CompressError, Run, VerificationKey};

    let blocks = 1usize << Profile::KEY28_LOG_ELEMENTS;
    let vk = VerificationKey::new_with_mode(&SEED, blocks, 16, AkitaSetupMode::Recursive)
        .expect("pinned key28 vk2");
    let ccs = empty_lane_ccs(Profile::KEY28_LOG_ELEMENTS as usize);
    let dummy_proof = super::compress_argument::honest();

    for bad_profile in [Profile::V2_TERNARY_KEY28, Profile::V2_RADIX7_KEY28.with_op_bound(128)] {
        let cols = 1usize << ccs.summary().log_cols();
        let layout = Layout::from_spans_radix(
            cols,
            blocks,
            bad_profile.field_digits(),
            bad_profile.digit_radix(),
            1,
            &vec![Span::Field; cols - 1],
        )
        .expect("layout");
        let setup = LaneSetup::new(ccs.clone(), layout, bad_profile, KeySpec::Seed(SEED))
            .expect("setup");
        let acc = LaneAccumulator::initial(setup.verifier_key());
        let state = vec![Fq::ZERO; 2 * setup.verifier_key().shape().state_width()];
        let fresh_cm = vec![Rq::ZERO; 16];
        let run = Run::of_setup(&setup, 1, acc.instance(), &fresh_cm, &state).expect("run");
        assert_eq!(
            crate::compress::verify(&vk, &[run], dummy_proof),
            Err(CompressError::Key("the key does not have v1's 2^19 blocks")),
            "default v1 compress::verify must refuse key28 vk"
        );
        let run = Run::of_setup(&setup, 1, acc.instance(), &fresh_cm, &state).expect("run");
        assert_eq!(
            crate::compress::verify_key28(&vk, &[run], dummy_proof),
            Err(CompressError::Statement("a run does not match the key28 radix-7 profile")),
            "compress::verify_key28 must reject unregistered profile {bad_profile:?}"
        );
    }
}

#[cfg(feature = "compress")]
#[test]
fn key28_kind15_file_matches_lean_byte_for_byte() {
    use crate::compress::key::SEED;
    use crate::lifecycle::{CompressedFinalProof, LaneIvcKey, RunStatement};

    let root = Case(load_json("compression_v2_binding/binding.json"));
    let k15 = root.sub("key28_kind15_file");
    let steps: Vec<u32> = k15.words("steps").into_iter().map(|s| s as u32).collect();
    assert_eq!(steps, vec![1, 2]);
    let main_rounds = k15.u64("main_rounds") as usize;
    let key_rounds = k15.u64("key_rounds") as usize;
    assert_eq!(main_rounds, 26, "[1, 2] steps on key28 select stock row (26, 27)");
    let lean_bytes = k15.hex("encoded_hex");

    // Verify Rust's own stock key28 layout selects the same 26 witness rounds for [1, 2] steps.
    let vk28 = crate::compress::VerificationKey::new_with_mode(
        &SEED,
        1usize << Profile::KEY28_LOG_ELEMENTS,
        16,
        crate::compress::AkitaSetupMode::Recursive,
    )
    .expect("pinned key28 recursive VK2");
    let rust_layout = crate::compress::place_runs_for(
        &[(1usize << Profile::KEY28_LOG_ELEMENTS, None), (1usize << Profile::KEY28_LOG_ELEMENTS, Some(384))],
        vk28.schedules(),
    )
    .expect("stock key28 layout for [1, 2] steps");
    assert_eq!(rust_layout.witness_vars, main_rounds);

    // Build a minimal key28 LaneIvcKey with matching shape (ell1 = 18, s = 4, deg = 7, w = 4,
    // kappa = 16, b = 4, op_bound = 27) so CompressedFinalProof::from_bytes parses Lean's bytes.
    let rows = 1usize << (6 + Profile::KEY28_LOG_ELEMENTS as usize);
    let matrices = vec![vec![], vec![], vec![], vec![]];
    let terms = vec![crate::circuit::ccs::Term { coeff: Fq::ONE, mats: vec![0, 0, 0, 0, 0, 0, 0] }];
    let ccs = Ccs::unpadded(rows, 16, matrices, terms, 4).expect("key28 shape CCS");
    let cols = 1usize << ccs.summary().log_cols();
    let blocks = 1usize << Profile::KEY28_LOG_ELEMENTS;
    let head = 1 + 2 * 4;
    let layout = Layout::from_spans_radix(cols, blocks, 23, 7, head, &vec![Span::Field; cols - head])
        .expect("key28 layout");
    let setup = LaneSetup::new(ccs, layout, Profile::V2_RADIX7_KEY28, KeySpec::Seed(SEED))
        .expect("key28 setup");
    let ivc_key = LaneIvcKey::from_setup(setup);
    let zero_state = [Fq::ZERO; 4];
    let statements: Vec<RunStatement<'_>> = steps
        .iter()
        .map(|&n| RunStatement { key: &ivc_key, steps: n, z0: &zero_state, zn: &zero_state })
        .collect();

    let decoded = CompressedFinalProof::from_bytes(&statements, &lean_bytes)
        .expect("Rust CompressedFinalProof::from_bytes must decode Lean Key28File bytes");
    assert_eq!(decoded.to_bytes(), lean_bytes, "kind-15 key28 round-trip must be byte-exact");
    assert_eq!(decoded.argument.rounds.len(), main_rounds);
    assert_eq!(decoded.argument.key_rounds.len(), key_rounds);

    let reject_cases = k15.list("reject_cases");
    assert_eq!(reject_cases.len(), 5);
    for case in &reject_cases {
        let name = case.str("name");
        let bytes = case.hex("encoded_hex");
        match name {
            "bad_rounds" => {
                // `from_bytes` parses the syntactically valid 25-round key sum-check; the verifier
                // rejects because `key_rounds.len() == 25 != 24`.
                let parsed = CompressedFinalProof::from_bytes(&statements, &bytes)
                    .expect("25-round key sum-check parses syntactically");
                assert_eq!(parsed.argument.rounds.len(), main_rounds);
                assert_eq!(parsed.argument.key_rounds.len(), key_rounds + 1);
                assert_eq!(
                    crate::verify_lane_ivc_compressed_key28(&vk28, &statements, &bytes),
                    Err(crate::CompressedReject::Argument(crate::compress::CompressError::Rejected(
                        "a sum-check has another number of rounds"
                    ))),
                    "opt-in key28 verifier must reject synthetic 25-round key sum-check with exact round-count error"
                );
            }
            _ => {
                assert!(
                    CompressedFinalProof::from_bytes(&statements, &bytes).is_err(),
                    "kind-15 reject {name} must fail CompressedFinalProof::from_bytes"
                );
            }
        }
    }
}

#[cfg(feature = "compress")]
#[test]
#[ignore = "recomputes pinned key28.vk and key28_direct.vk from SEED; run in release"]
fn key28_vk2_recomputation_matches_pinned() {
    use crate::compress::key::SEED;
    use crate::compress::{AkitaSetupMode, ProverKey, VerificationKey};

    let blocks = 1usize << Profile::KEY28_LOG_ELEMENTS;
    for mode in [AkitaSetupMode::Recursive, AkitaSetupMode::Direct] {
        let pinned = VerificationKey::new_with_mode(&SEED, blocks, 16, mode).expect("pinned");
        let (pk, _) = ProverKey::new_with_shared_key_and_mode(&SEED, blocks, 16, mode)
            .expect("recompute key28");
        assert_eq!(pk.verification_key().to_bytes(), pinned.to_bytes(), "mode={mode:?}");
    }
}

#[cfg(feature = "compress")]
#[test]
#[ignore = "generates real full-size Rust key28 kind-15 proof fixture; run in release with --test-threads=1"]
fn emit_real_key28_kind15_vector() {
    use std::fmt::Write as _;
    use std::string::String;

    use pgl_testvec::{sha256_hex, vectors_dir};

    use crate::compress::key::{self, SEED};
    use crate::compress::layout::LOOKUPS;
    use crate::compress::{
        AkitaSetupMode, ProverKey, Run, claimed_sum, claims, inverse_point, layout_for, sumcheck,
        transcript::Statement, verifier, weights::{self, Uses},
    };
    use crate::lifecycle::{
        CompressedFinalProof, RunStatement, compress_lane_ivc, verify_lane_ivc_compressed_key28,
    };

    let meta = load_json("lane_package_key28/fprime_key28.json");
    let (ccs_bytes, witness_bytes, inputs) = circuit_files(&meta);
    let pkg = Package::from_bytes_with_profile(&ccs_bytes, &witness_bytes, inputs, Profile::V2_RADIX7_KEY28)
        .expect("load Lean key28 F' package");
    let app = chain::circuit();
    let spans = vec![Span::Field; app.columns() - 9];
    let assembly = LaneAssembly::new(pkg, app, &spans).expect("assemble key28");

    let blocks = 1usize << Profile::KEY28_LOG_ELEMENTS;
    let (pk, shared) = ProverKey::new_with_shared_key_and_mode(
        &SEED,
        blocks,
        16,
        AkitaSetupMode::Recursive,
    )
    .expect("commit key28");
    let vk = pk.verification_key();
    let vk_bytes = vk.to_bytes();
    assert_eq!(&vk_bytes[..16], b"PGL-COMPRESS-VK2");

    let ivc_key = LaneIvcKey::new(assembly.clone(), SEED);
    let mut setup = ivc_key.prover_setup();
    assert!(setup.share_commitment_key(&shared), "key28 setup must share Akita commitment key");
    let cpu = Cpu::default();

    let z0 = [1u64, 2, 3, 4].map(Fq::reduce);
    let mut ivc = LaneIvc::start(&assembly, &setup, &cpu, &z0).expect("key28 start");
    ivc.step(&[]).expect("step 0 (base)");
    let z1: [Fq; 4] = ivc.state().try_into().expect("state width 4");
    ivc.step(&[]).expect("step 1 (recursive F' with bounded-nonce Q15)");
    let z2: [Fq; 4] = ivc.state().try_into().expect("state width 4");

    let proof = compress_lane_ivc(&pk, &[(&ivc_key, &ivc)]).expect("compress 1x2 key28");
    let proof_bytes = proof.to_bytes();
    let stmt = RunStatement { key: &ivc_key, steps: ivc.steps(), z0: &z0[..], zn: &z2[..] };
    verify_lane_ivc_compressed_key28(vk, &[stmt], &proof_bytes).expect("real key28 proof must verify");

    // Replay every intermediate value through Rust's verifier internals so Lean checks exact parity.
    let decoded = CompressedFinalProof::from_bytes(&[stmt], &proof_bytes).expect("decode proof");
    let part = &decoded.runs[0];
    let mut state = part.input_state.clone();
    state.extend(ivc_key.state_hash(stmt.steps, stmt.z0, stmt.zn, &part.running));
    let cm = part.fresh.as_ref().expect("fresh commitment").elements();
    let run = Run::new(&ivc_key, stmt.steps, &part.running, cm, &state).expect("run");
    let runs = [run];
    let layout = layout_for(&runs, vk).expect("layout");
    let commitments = verifier::commitments(vk, &layout).expect("commitments");
    let counts = crate::compress::counts(&runs, &layout, commitments);
    let run_words: Vec<Vec<Fq>> = runs.iter().map(crate::compress::claim::run_words).collect();
    let draws = verifier::draws(&Statement { key: &vk_bytes, runs: &run_words }, counts, &decoded.argument)
        .expect("draws");
    let rho_fresh: Vec<Vec<E>> = draws.fresh.iter().map(|(_, _, rho)| rho.clone()).collect();
    let claim_list = claims(&runs, &rho_fresh);

    let (alpha, gamma, fresh_rho) = &draws.fresh[0];
    let fresh_final = sumcheck::check(&decoded.argument.fresh[0], fresh_rho, E::ZERO).expect("fresh sumcheck");
    assert_eq!(
        fresh_final,
        crate::compress::claim::fresh_value(runs[0].setup(), runs[0].state(), alpha, *gamma, fresh_rho, &decoded.argument.named[1])
    );
    let running_acc = runs[0].running().expect("running acc");
    assert!(crate::compress::claim::check(
        runs[0].setup(),
        running_acc,
        runs[0].scale(running_acc),
        &decoded.argument.named[0]
    ));

    let cs = claimed_sum(&claim_list, &decoded.argument.named, &draws.challenges);
    let main_final = sumcheck::check(&decoded.argument.rounds, &draws.rho, cs).expect("main sumcheck");
    let key_final = sumcheck::check(&decoded.argument.key_rounds, &draws.zeta, decoded.argument.key_part)
        .expect("key sumcheck");
    let (row_point, row_scale) = key::row_point_for(draws.challenges.omega, layout.row_vars).expect("row point");
    let uses = Uses::new(&layout, &draws.challenges, &draws.rho);
    let key_weight = key::weight_at(&uses, &draws.zeta);
    assert_eq!(key_final, row_scale * decoded.argument.key_value * key_weight);

    let closed = weights::closed_part(&claim_list, &layout, &draws.challenges, &uses, &draws.rho).expect("closed part");
    let matrices = weights::matrix_part(&claim_list, &draws.challenges, &uses);
    let inv_value = weights::equality(&draws.column, LOOKUPS)
        .iter()
        .zip(&decoded.argument.inverse_values)
        .fold(E::ZERO, |s, (&w, &v)| s + w * v);
    let mut key_point = draws.zeta.clone();
    key_point.extend(row_point);
    let inv_point = inverse_point(&layout, &draws.rho, &draws.column);

    let session_prefix = b"ProtogaLattice/v1/compress/akita";
    assert_eq!(&draws.session[..session_prefix.len()], session_prefix);
    let session_words: Vec<u64> = draws.session[session_prefix.len()..]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| u64::from_le_bytes(c))
        .collect();
    assert_eq!(session_words.len(), 4);

    let fmt_e = |x: E| format!("[{}, {}]", x.re.get(), x.im.get());
    let fmt_es = |xs: &[E]| -> String {
        let mut s = String::from("[");
        for (i, &x) in xs.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            let _ = write!(s, "[{}, {}]", x.re.get(), x.im.get());
        }
        s.push(']');
        s
    };
    let fmt_state = |st: &[Fq; 4]| {
        format!("[\"{}\", \"{}\", \"{}\", \"{}\"]", st[0].get(), st[1].get(), st[2].get(), st[3].get())
    };

    let dir = vectors_dir().join("compression_v2_binding");
    let bin_path = dir.join("kind15_key28_real.bin");
    std::fs::write(&bin_path, &proof_bytes).expect("write kind15_key28_real.bin");

    let pp = ivc_key.lane_key().pp();
    let pp_words = pp.words();
    let json = format!(
        "{{\n\
  \"schema\": \"pgl-vectors/compression_v2_binding/kind15_key28_real/v1\",\n\
  \"file\": \"kind15_key28_real.bin\",\n\
  \"steps\": {},\n\
  \"row\": [{}, {}],\n\
  \"final_bytes\": {},\n\
  \"final_sha256\": \"{}\",\n\
  \"verification_key_sha256\": \"{}\",\n\
  \"pp\": [{}, {}, {}, {}],\n\
  \"states\": [{}, {}, {}],\n\
  \"commitments_len\": [{}, {}],\n\
  \"session_words\": [{}, {}, {}, {}],\n\
  \"fresh_final\": {},\n\
  \"claimed_sum\": {},\n\
  \"main_final\": {},\n\
  \"key_final\": {},\n\
  \"row_scale\": {},\n\
  \"key_weight\": {},\n\
  \"closed_part\": {},\n\
  \"matrix_part\": {},\n\
  \"openings\": [\n\
    {{\"name\": \"key\", \"point\": {}, \"value\": {}}},\n\
    {{\"name\": \"witness\", \"point\": {}, \"value\": {}}},\n\
    {{\"name\": \"inverse\", \"point\": {}, \"value\": {}}}\n\
  ]\n\
}}\n",
        stmt.steps,
        layout.witness_vars,
        layout.inverse_vars,
        proof_bytes.len(),
        sha256_hex(&proof_bytes),
        sha256_hex(&vk_bytes),
        pp_words[0].get(),
        pp_words[1].get(),
        pp_words[2].get(),
        pp_words[3].get(),
        fmt_state(&z0),
        fmt_state(&z1),
        fmt_state(&z2),
        commitments[0],
        commitments[1],
        session_words[0],
        session_words[1],
        session_words[2],
        session_words[3],
        fmt_e(fresh_final),
        fmt_e(cs),
        fmt_e(main_final),
        fmt_e(key_final),
        fmt_e(row_scale),
        fmt_e(key_weight),
        fmt_e(closed),
        fmt_e(matrices),
        fmt_es(&key_point),
        fmt_e(decoded.argument.key_value),
        fmt_es(&draws.rho),
        fmt_e(decoded.argument.witness_value),
        fmt_es(&inv_point),
        fmt_e(inv_value),
    );
    std::fs::write(dir.join("kind15_key28_real.json"), json).expect("write kind15_key28_real.json");
}

#[cfg(feature = "compress")]
#[test]
fn key28_real_kind15_fixture_verifies_and_rejects_mutations() {
    use pgl_testvec::{sha256_hex, vectors_dir};

    use crate::compress::key::SEED;
    use crate::compress::{AkitaSetupMode, CompressError, VerificationKey};
    use crate::lifecycle::{
        CompressedFinalProof, CompressedReject, RunStatement, verify_lane_ivc,
        verify_lane_ivc_compressed, verify_lane_ivc_compressed_key28,
    };

    let fixture = Case(load_json("compression_v2_binding/kind15_key28_real.json"));
    assert_eq!(fixture.str("schema"), "pgl-vectors/compression_v2_binding/kind15_key28_real/v1");
    let proof_bytes = std::fs::read(vectors_dir().join("compression_v2_binding").join(fixture.str("file")))
        .expect("read kind15_key28_real.bin");
    assert_eq!(proof_bytes.len() as u64, fixture.u64("final_bytes"));
    assert_eq!(sha256_hex(&proof_bytes), fixture.str("final_sha256"));

    let blocks = 1usize << Profile::KEY28_LOG_ELEMENTS;
    let vk = VerificationKey::new_with_mode(&SEED, blocks, 16, AkitaSetupMode::Recursive)
        .expect("pinned key28 recursive VK2");
    let vk_direct = VerificationKey::new_with_mode(&SEED, blocks, 16, AkitaSetupMode::Direct)
        .expect("pinned key28 direct VK2");
    assert_eq!(sha256_hex(&vk.to_bytes()), fixture.str("verification_key_sha256"));

    let meta = load_json("lane_package_key28/fprime_key28.json");
    let (ccs_bytes, witness_bytes, inputs) = circuit_files(&meta);
    let pkg = Package::from_bytes_with_profile(&ccs_bytes, &witness_bytes, inputs, Profile::V2_RADIX7_KEY28)
        .expect("load Lean key28 F' package");
    let app = chain::circuit();
    let spans = vec![Span::Field; app.columns() - 9];
    let assembly = LaneAssembly::new(pkg, app, &spans).expect("assemble key28");
    let ivc_key = LaneIvcKey::new(assembly.clone(), SEED);
    let pp_actual: Vec<u64> = ivc_key.lane_key().pp().words().iter().map(|w| w.get()).collect();
    assert_eq!(pp_actual, fixture.words("pp"));

    let steps = fixture.u64("steps") as usize;
    let states = fixture.0["states"].as_array().expect("states");
    assert_eq!(states.len(), steps + 1, "states length must equal steps + 1");
    let parse_state = |idx: usize| -> Vec<Fq> {
        states[idx]
            .as_array()
            .expect("state words")
            .iter()
            .map(|v| Fq::from_canonical(v.as_str().expect("word").parse().expect("u64")).expect("canonical"))
            .collect()
    };
    let z0 = parse_state(0);
    let zn = parse_state(steps);
    let stmt = RunStatement { key: &ivc_key, steps: steps as u32, z0: &z0, zn: &zn };

    // Default v1-only verifier must refuse key28 keys and runs.
    assert_eq!(
        verify_lane_ivc_compressed(&vk, &[stmt], &proof_bytes),
        Err(CompressedReject::Argument(CompressError::Key("the key does not have v1's 2^19 blocks"))),
        "default v1-only verify_lane_ivc_compressed must refuse key28"
    );

    // Explicit opt-in key28 verifier must accept the real proof.
    verify_lane_ivc_compressed_key28(&vk, &[stmt], &proof_bytes)
        .expect("opt-in verify_lane_ivc_compressed_key28 must accept committed real key28 kind-15 proof");

    // Opt-in `compress::verify_key28` must reject v1 keys and unpinned Direct-mode VK2 keys.
    let vk_v1 = VerificationKey::new(&SEED, crate::compress::key::V1_BLOCKS).expect("pinned v1 vk");
    assert_eq!(
        verify_lane_ivc_compressed_key28(&vk_v1, &[stmt], &proof_bytes),
        Err(CompressedReject::Argument(CompressError::Key("the key does not match the recursive key28 profile"))),
        "key28 verifier must refuse v1 key30.vk"
    );
    assert!(
        matches!(
            verify_lane_ivc_compressed_key28(&vk_direct, &[stmt], &proof_bytes),
            Err(CompressedReject::Argument(CompressError::Key(_)))
        ),
        "key28 verifier must refuse unpinned Direct-mode key28_direct.vk"
    );

    // Isolated mutations across framing, statement, sum-check, round count, and opening must all
    // fail with their expected rejection reason.
    let mut bad_header = proof_bytes.clone();
    bad_header[3] ^= 1;
    assert_eq!(
        verify_lane_ivc_compressed_key28(&vk, &[stmt], &bad_header),
        Err(CompressedReject::Encoding(FormatError::Header)),
        "corrupted kind byte must fail framing"
    );

    assert_eq!(
        verify_lane_ivc_compressed_key28(&vk, &[stmt], &proof_bytes[..proof_bytes.len() - 1]),
        Err(CompressedReject::Encoding(FormatError::Length)),
        "truncated proof must fail framing"
    );

    let mut bad_endpoint = zn.clone();
    bad_endpoint[0] += Fq::ONE;
    let bad_stmt = RunStatement { key: &ivc_key, steps: stmt.steps, z0: &z0, zn: &bad_endpoint };
    assert!(
        matches!(
            verify_lane_ivc_compressed_key28(&vk, &[bad_stmt], &proof_bytes),
            Err(CompressedReject::Argument(CompressError::Rejected(_)))
        ),
        "wrong final state must fail transcript/argument checks"
    );

    let mut bad_opening = proof_bytes.clone();
    let last = bad_opening.len() - 1;
    bad_opening[last] ^= 1;
    assert!(
        matches!(
            verify_lane_ivc_compressed_key28(&vk, &[stmt], &bad_opening),
            Err(CompressedReject::Argument(CompressError::Rejected(_) | CompressError::Akita(_)))
        ),
        "corrupted Akita opening must fail opening verification"
    );

    let fresh_offset = 5 + 1912 * 8 + 1024 * 8 + 4 * 8;
    let mut bad_fresh = proof_bytes.clone();
    bad_fresh[fresh_offset] ^= 1;
    assert!(
        matches!(
            verify_lane_ivc_compressed_key28(&vk, &[stmt], &bad_fresh),
            Err(CompressedReject::Argument(CompressError::Rejected(_)))
        ),
        "corrupted fresh sum-check must fail verification"
    );

    // Non-vacuous bad_rounds check on the real proof: splice one extra key round (25 != 24).
    let mut bad_key_rounds = CompressedFinalProof::from_bytes(&[stmt], &proof_bytes).expect("decode real proof");
    bad_key_rounds.argument.key_rounds.push([E::ZERO; 3]);
    assert_eq!(
        verify_lane_ivc_compressed_key28(&vk, &[stmt], &bad_key_rounds.to_bytes()),
        Err(CompressedReject::Argument(CompressError::Rejected("a sum-check has another number of rounds"))),
        "25-round key sum-check spliced into real proof must hit the exact round-count rejection"
    );

    // Helper: recompute prover-controlled sum-check rounds (main + key, and optionally fresh) so
    // every round sum holds under the recomputed challenges for a given (run, argument) pair.
    let recompute_rounds = |runs: &[crate::compress::Run<'_>], arg: &mut crate::compress::Proof, recompute_fresh: bool| {
        let vk_bytes = vk.to_bytes();
        let layout = crate::compress::layout_for(runs, &vk).expect("layout");
        let commitments = crate::compress::verifier::commitments(&vk, &layout).expect("commitments");
        let counts = crate::compress::counts(runs, &layout, commitments);
        let run_words: Vec<Vec<Fq>> = runs.iter().map(crate::compress::claim::run_words).collect();
        let mut sponge = crate::compress::transcript::sponge(
            &crate::compress::transcript::Statement { key: &vk_bytes, runs: &run_words },
            &counts,
        );
        let mut phase = crate::compress::transcript::start(
            &mut sponge,
            &crate::compress::transcript::Statement { key: &vk_bytes, runs: &run_words },
            counts.clone(),
        )
        .witness(&arg.witness_commitment);
        for (each, rounds) in counts.fresh.iter().zip(&mut arg.fresh) {
            let _ = phase.start(each.rounds);
            let mut fclaim = E::ZERO;
            for round in rounds.iter_mut() {
                if recompute_fresh {
                    // Degree-8 fresh round poly: adjust linear term round[1] so p(0) + p(1) == fclaim.
                    let rest: E = round[2..].iter().copied().fold(E::ZERO, |a, b| a + b);
                    round[1] = fclaim - (round[0] + round[0] + rest);
                }
                let r = phase.round(round);
                if recompute_fresh {
                    let mut val = E::ZERO;
                    for &c in round.iter().rev() {
                        val = val * r + c;
                    }
                    fclaim = val;
                }
            }
        }
        let pre_draws = crate::compress::verifier::draws(
            &crate::compress::transcript::Statement { key: &vk_bytes, runs: &run_words },
            counts.clone(),
            arg,
        )
        .expect("recomputed draws");
        let rho_fresh: Vec<Vec<E>> = pre_draws.fresh.iter().map(|(_, _, r)| r.clone()).collect();
        let forged_claims = crate::compress::claims(runs, &rho_fresh);
        let new_claimed_sum = crate::compress::claimed_sum(&forged_claims, &arg.named, &pre_draws.challenges);
        let named_words: Vec<Vec<Fq>> = arg.named.iter().map(crate::compress::claim::named_words).collect();
        let (_, phase) = phase.named(&named_words);
        let (_, mut main_phase) = phase.inverse(&arg.inverse_commitment);
        let mut claim = new_claimed_sum;
        for round in &mut arg.rounds {
            round[1] = claim - (round[0] + round[0] + round[2] + round[3]);
            let r = crate::compress::transcript::Rounds::round(&mut main_phase, round);
            claim = round[0] + r * (round[1] + r * (round[2] + r * round[3]));
        }
        let (_, mut key_phase) = main_phase.values(arg.witness_value, &arg.inverse_values, arg.key_part);
        let mut kclaim = arg.key_part;
        for round in &mut arg.key_rounds {
            round[1] = kclaim - (round[0] + round[0] + round[2]);
            let r = crate::compress::transcript::Rounds::round(&mut key_phase, round);
            kclaim = round[0] + r * (round[1] + r * round[2]);
        }
    };

    // 1. Adaptive tamper on fresh named value + recomputed main & key sum-checks -> rejected by FreshCheck.
    let mut forged_fresh = CompressedFinalProof::from_bytes(&[stmt], &proof_bytes).expect("decode real proof");
    forged_fresh.argument.named[1].eval_k[0] += E::ONE;
    {
        let part = &forged_fresh.runs[0];
        let mut state = part.input_state.clone();
        state.extend(ivc_key.state_hash(stmt.steps, stmt.z0, stmt.zn, &part.running));
        let cm = part.fresh.as_ref().expect("fresh cm").elements();
        let run = crate::compress::Run::new(&ivc_key, stmt.steps, &part.running, cm, &state).expect("run");
        recompute_rounds(&[run], &mut forged_fresh.argument, false);
    }
    assert_eq!(
        verify_lane_ivc_compressed_key28(&vk, &[stmt], &forged_fresh.to_bytes()),
        Err(CompressedReject::Argument(CompressError::Rejected("a run's fresh sum-check ends in another value"))),
        "adaptive recomputed-transcript forgery on fresh named value must be rejected by FreshCheck"
    );

    // 2. Adaptive tamper PAST FreshCheck: mutate running claim `named[0].eval_a[0][0]` (leaving
    // the fresh claim untouched so FreshCheck passes) and recompute every downstream main & key
    // round; ClaimCheck must reject with its exact reason through the public gate.
    let mut forged_running = CompressedFinalProof::from_bytes(&[stmt], &proof_bytes).expect("decode real proof");
    forged_running.argument.named[0].eval_a[0][0] += E::ONE;
    {
        let part = &forged_running.runs[0];
        let mut state = part.input_state.clone();
        state.extend(ivc_key.state_hash(stmt.steps, stmt.z0, stmt.zn, &part.running));
        let cm = part.fresh.as_ref().expect("fresh cm").elements();
        let run = crate::compress::Run::new(&ivc_key, stmt.steps, &part.running, cm, &state).expect("run");
        recompute_rounds(&[run], &mut forged_running.argument, false);
    }
    assert_eq!(
        verify_lane_ivc_compressed_key28(&vk, &[stmt], &forged_running.to_bytes()),
        Err(CompressedReject::Argument(CompressError::Rejected("a run's named values fail its accumulator's check"))),
        "adaptive recomputed-transcript forgery on running named value must pass FreshCheck and hit ClaimCheck"
    );

    // 3a. Different seed -> rejected by seed binding (`CompressError::Statement`).
    let alt_seed = [0xABu8; 32];
    let alt_seed_key = LaneIvcKey::new(assembly.clone(), alt_seed);
    let alt_seed_stmt = RunStatement { key: &alt_seed_key, steps: stmt.steps, z0: &z0, zn: &zn };
    assert_eq!(
        verify_lane_ivc_compressed_key28(&vk, &[alt_seed_stmt], &proof_bytes),
        Err(CompressedReject::Argument(CompressError::Statement("a run's key is not of the pinned key's seed"))),
        "different seed must be rejected at statement/seed check"
    );

    // 3b. Isolated altered caller-supplied `pp` digest on the exact same circuit and SEED:
    // increment only `pp[0]` by 1, recompute the dependent `state_hash`, and adaptively recompute
    // all prover-controlled fresh, main, and key sum-check rounds under the new transcript;
    // public `compress::verify_key28` must still reject at FreshCheck with its exact reason.
    let mut forged_pp = CompressedFinalProof::from_bytes(&[stmt], &proof_bytes).expect("decode real proof");
    let mut alt_pp_words = *ivc_key.lane_key().pp().words();
    alt_pp_words[0] += Fq::ONE;
    let alt_pp_lane_key = crate::LaneKey::new(
        ivc_key.lane_key().summary().clone(),
        &Profile::V2_RADIX7_KEY28,
        crate::support::commitment::PpDigest::from_words(alt_pp_words),
    )
    .expect("altered pp lane key");
    let part = &forged_pp.runs[0];
    let mut alt_state = part.input_state.clone();
    alt_state.extend(crate::lifecycle::state_hash(&alt_pp_lane_key, stmt.steps, &z0, &zn, part.running.digest()));
    assert_ne!(
        alt_state[4..],
        ivc_key.state_hash(stmt.steps, &z0, &zn, &part.running)[..],
        "isolated pp[0] tamper must change state_hash"
    );
    let cm = part.fresh.as_ref().expect("fresh cm").elements();
    let alt_pp_run = crate::compress::Run::new(&ivc_key, stmt.steps, &part.running, cm, &alt_state).expect("run with altered pp state_hash");
    recompute_rounds(&[alt_pp_run], &mut forged_pp.argument, true);
    let alt_pp_run = crate::compress::Run::new(&ivc_key, stmt.steps, &part.running, cm, &alt_state).expect("run with altered pp state_hash");
    assert_eq!(
        crate::compress::verify_key28(&vk, &[alt_pp_run], &forged_pp.argument),
        Err(CompressError::Rejected("a run's fresh sum-check ends in another value")),
        "isolated altered LaneKey pp[0] with recomputed state_hash and fresh+main+key sum-checks must be rejected by FreshCheck"
    );

    // Kind-14 clear final-proof check on key28 (`LaneIvc::finish` -> `verify_lane_ivc`), plus
    // full-size (`log_m = 18`) non-zero DR-041 nonce ordering & swap-rejection check.
    let setup = ivc_key.prover_setup();
    let cpu = Cpu::default();
    let mut tested_nonzero_swap = false;
    for offset in 0u64..8 {
        let start = [1 + offset, 2 + offset, 3 + offset, 4 + offset].map(Fq::reduce);
        let mut ivc = LaneIvc::start(&assembly, &setup, &cpu, &start).expect("key28 kind-14 start");
        ivc.step(&[]).expect("step 0");
        ivc.step(&[]).expect("step 1");
        let final_state = ivc.state().to_vec();
        let kind14_proof = ivc.finish().expect("finish").expect("non-empty kind-14 proof");
        let step_proof_bytes = kind14_proof.bundle().proof();
        assert_eq!(step_proof_bytes.len(), 5856, "key28 step proof must be 5,856 bytes (728 words + 4 nonces)");
        let nonces: [u64; 4] = core::array::from_fn(|i| {
            let s = step_proof_bytes.len() - 32 + 8 * i;
            u64::from_le_bytes(step_proof_bytes[s..s + 8].try_into().unwrap())
        });
        let kind14 = kind14_proof.to_bytes();
        verify_lane_ivc(&ivc_key, 2, &start, &final_state, Some(&kind14))
            .expect("verify_lane_ivc must accept honest 2-step key28 kind-14 proof");
        if offset == 0 {
            let mut bad_state = final_state.clone();
            bad_state[0] += Fq::ONE;
            assert!(
                verify_lane_ivc(&ivc_key, 2, &start, &bad_state, Some(&kind14)).is_err(),
                "verify_lane_ivc must reject wrong final state on key28"
            );
        }
        if nonces.iter().any(|&n| n != 0) && nonces.iter().any(|&n| n != nonces[0]) {
            let swap_j = (1..4).find(|&j| nonces[j] != nonces[0]).expect("distinct nonce index");
            let proof_pos = kind14
                .windows(step_proof_bytes.len())
                .position(|w| w == step_proof_bytes)
                .expect("locate 5,856-byte step proof inside kind-14 encoding");
            let mut swapped_kind14 = kind14.clone();
            let off0 = proof_pos + step_proof_bytes.len() - 32;
            let offj = off0 + 8 * swap_j;
            for b in 0..8 {
                swapped_kind14.swap(off0 + b, offj + b);
            }
            assert!(
                verify_lane_ivc(&ivc_key, 2, &start, &final_state, Some(&swapped_kind14)).is_err(),
                "swapping two distinct non-zero DR-041 nonces {nonces:?} at full size log_m=18 must be rejected"
            );
            tested_nonzero_swap = true;
            break;
        }
    }
    assert!(tested_nonzero_swap, "expected a full-size log_m=18 key28 run with distinct non-zero nonces");
}
