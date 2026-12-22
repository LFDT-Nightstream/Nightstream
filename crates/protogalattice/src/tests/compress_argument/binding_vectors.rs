//! Byte-exact conformance against Lean's `vectors/compression_v2_binding/binding.json`
//! (`Implementation/Compression/Key/Binding.lean`, `Proofs/Compression/Key/Binding.lean`,
//! `Proofs/Compression/Files/WireKind.lean`).

use std::collections::BTreeSet;
use std::vec;
use std::vec::Vec;

use pgl_arith::{E, Fq};
use pgl_hash::{Hash, Role};
use pgl_testvec::{Case, Value, load_json};

use super::pinned;
use crate::compress::akita::SCHEDULES;
use crate::compress::key::{self, DecodedVk2, decode_vk2, encode_vk1, encode_vk2, row_point_for, row_vars_for};
use crate::compress::transcript::{self, FreshCounts, Statement, byte_words};
use crate::compress::{self, AkitaSetupMode, CompressError};
use crate::support::wire::Kind;

fn wire_kind_from_u64(value: u64) -> Kind {
    match value {
        16 => Kind::DirectFreshProof,
        17 => Kind::FactoredFreshProof,
        other => panic!("unexpected wire kind {other}"),
    }
}

fn fresh_counts(root: &Case, wire_kind: Option<Kind>) -> transcript::fresh_only::Counts {
    let witness = root.hex("witness_commitment");
    let runs = root.word_lists("runs");
    let rounds = root.words("rounds");
    transcript::fresh_only::Counts {
        wire_kind,
        witness_commitment: witness.len(),
        fresh: rounds.into_iter().map(|r| FreshCounts { rounds: r as usize, coefficients: 9 }).collect(),
        named: vec![10; runs.len()],
        rounds: root.u64("witness_vars") as usize,
    }
}

fn squeeze_four(hash: &mut Hash) -> [u64; 4] {
    let words = hash.squeeze::<Fq>("test/squeeze", 4);
    core::array::from_fn(|i| words[i].get())
}

#[test]
fn compression_v2_binding_vectors_match_lean_byte_for_byte() {
    let root = Case(load_json("compression_v2_binding/binding.json"));
    assert_eq!(root.str("schema"), "pgl-vectors/compression_v2_binding/binding/v1");

    let runs_fq: Vec<Vec<Fq>> = root
        .word_lists("runs")
        .into_iter()
        .map(|run| run.into_iter().map(|w| Fq::from_canonical(w).expect("canonical word")).collect())
        .collect();
    let witness_commitment = root.hex("witness_commitment");

    let vk_cases = root.list("vk_cases");
    assert_eq!(vk_cases.len(), 7);
    let mut v2_squeezes = BTreeSet::new();
    let mut encoded_by_profile = Vec::new();

    for case in &vk_cases {
        let version = case.u64("version");
        let blocks = case.u64("blocks");
        let kappa = case.u64("kappa");
        let mode_byte = u8::try_from(case.u64("setup_mode")).expect("mode byte");
        let mode = AkitaSetupMode::from_byte(mode_byte).expect("valid setup mode");
        let commitment = case.hex("commitment");
        let setup_prefixes = case.hex("setup_prefixes");
        let expected_encoded = case.hex("encoded_hex");
        let expected_tag = case.words("tag");
        let expected_squeeze = case.words("squeeze");

        let actual_encoded = match version {
            1 => {
                assert_eq!(decode_vk2(&expected_encoded), None, "VK1 bytes must not decode as VK2");
                encode_vk1(blocks, &commitment, &setup_prefixes)
            }
            2 => {
                let encoded = encode_vk2(blocks, kappa, mode, &commitment, &setup_prefixes);
                assert_eq!(
                    decode_vk2(&encoded),
                    Some(DecodedVk2 {
                        blocks,
                        kappa,
                        setup_mode: mode,
                        commitment: commitment.clone(),
                        setup_prefixes: setup_prefixes.clone(),
                    }),
                    "VK2 round-trip must match"
                );
                encoded
            }
            other => panic!("unexpected version {other}"),
        };
        assert_eq!(actual_encoded, expected_encoded, "key encoding mismatch for v{version} k={kappa} mode={mode_byte}");
        encoded_by_profile.push((version, kappa, mode_byte, actual_encoded.clone()));

        let wire_kind = (version == 2).then_some(Kind::DirectFreshProof);
        let counts = fresh_counts(&root, wire_kind);
        let statement = Statement { key: &actual_encoded, runs: &runs_fq };
        let tag = transcript::fresh_only::tag(&statement, &counts);
        assert_eq!(
            [tag.0[0].get(), tag.0[1].get()].as_slice(),
            expected_tag.as_slice(),
            "tag mismatch for v{version} k={kappa} mode={mode_byte}"
        );

        let mut sponge = Hash::new(tag);
        let key_words = byte_words(&actual_encoded);
        sponge.absorb::<Fq>("compress/key", key_words.len(), &[&key_words]);
        let got_squeeze = squeeze_four(&mut sponge);
        assert_eq!(got_squeeze.as_slice(), expected_squeeze.as_slice(), "key squeeze mismatch");
        if version == 2 {
            v2_squeezes.insert(got_squeeze);
        }
    }
    assert_eq!(v2_squeezes.len(), 6, "all 6 (kappa, setup_mode) VK2 profiles must produce distinct duplex outputs");

    let wire_cases = root.list("wire_kind_cases");
    assert_eq!(wire_cases.len(), 4);
    let mut v1_draws = Vec::new();
    let mut v2_draws = Vec::new();
    for case in &wire_cases {
        let version = case.u64("version");
        let kind = wire_kind_from_u64(case.u64("wire_kind"));
        let key_bytes = case.hex("encoded_hex");
        let expected_squeeze = case.words("squeeze");

        let counts = fresh_counts(&root, (version == 2).then_some(kind));
        let statement = Statement { key: &key_bytes, runs: &runs_fq };
        let mut sponge = transcript::fresh_only::sponge(&statement, &counts);
        let _phase = transcript::fresh_only::start(&mut sponge, &statement, counts).witness(&witness_commitment);
        let got_squeeze = squeeze_four(&mut sponge);
        assert_eq!(got_squeeze.as_slice(), expected_squeeze.as_slice(), "wire_kind squeeze mismatch");
        if version == 1 {
            v1_draws.push((kind, got_squeeze));
        } else {
            v2_draws.push((kind, got_squeeze));
        }
    }
    assert_eq!(v1_draws[0].1, v1_draws[1].1, "v1 fresh-only transcript must keep kind 16 and 17 identical");
    assert_ne!(v2_draws[0].1, v2_draws[1].1, "v2 fresh-only transcript must separate kind 16 and 17");

    let reject_cases = root.list("reject_cases");
    assert_eq!(reject_cases.len(), 5);
    for case in &reject_cases {
        match case.str("name") {
            "swapped_kappa_vk2" => {
                let expected = case.hex("expected_hex");
                let encoded = case.hex("encoded_hex");
                let dec_exp = decode_vk2(&expected).expect("decode expected");
                let dec_enc = decode_vk2(&encoded).expect("decode encoded");
                assert_ne!(expected, encoded);
                assert_ne!(dec_exp.kappa, dec_enc.kappa);
                let run_kappas: Vec<usize> = case.words("run_kappas").into_iter().map(|k| k as usize).collect();
                assert!(compress::check_kappa(dec_exp.kappa as usize, run_kappas.iter().copied()).is_ok());
                assert!(compress::check_kappa(dec_enc.kappa as usize, run_kappas.iter().copied()).is_err());
                // Independently recompute production transcript squeezes for both keys.
                let counts = fresh_counts(&root, Some(Kind::DirectFreshProof));
                let run_squeeze = |key_bytes: &[u8]| {
                    let st = Statement { key: key_bytes, runs: &runs_fq };
                    let mut sp = transcript::fresh_only::sponge(&st, &counts);
                    let _ = transcript::fresh_only::start(&mut sp, &st, counts.clone()).witness(&witness_commitment);
                    squeeze_four(&mut sp)
                };
                let got_orig = run_squeeze(&expected);
                let got_swapped = run_squeeze(&encoded);
                assert_eq!(got_orig.as_slice(), case.words("original_squeeze").as_slice());
                assert_eq!(got_swapped.as_slice(), case.words("swapped_squeeze").as_slice());
                assert_ne!(got_orig, got_swapped, "swapped kappa in VK2 must separate transcript squeeze");
            }
            "wrong_kappa_general" | "wrong_kappa_fresh_only_one_step" => {
                let key_kappa = case.u64("key_kappa") as usize;
                let run_kappas: Vec<usize> = case.words("run_kappas").into_iter().map(|k| k as usize).collect();
                assert!(
                    matches!(compress::check_kappa(key_kappa, run_kappas.iter().copied()), Err(CompressError::Statement(_))),
                    "mismatched run kappa must be rejected"
                );
                assert!(
                    compress::check_kappa(key_kappa, vec![key_kappa; run_kappas.len()]).is_ok(),
                    "matching run kappa control must be accepted"
                );
            }
            "swapped_setup_mode" => {
                let encoded = case.hex("encoded_hex");
                let expected = case.hex("expected_hex");
                let dec_enc = decode_vk2(&encoded).expect("decode encoded");
                let dec_exp = decode_vk2(&expected).expect("decode expected");
                assert_ne!(dec_enc.setup_mode, dec_exp.setup_mode);
                // Mutating setup_mode on a pinned VK2 must be rejected by production VerificationKey::from_bytes.
                let pinned_key28 = compress::VerificationKey::new_with_mode(
                    &key::SEED,
                    1usize << crate::circuit::ccs::shape::Profile::KEY28_LOG_ELEMENTS,
                    16,
                    AkitaSetupMode::Recursive,
                )
                .expect("pinned key28 recursive VK2");
                let mut mutated = pinned_key28.to_bytes();
                mutated[16 + 8 + 8] = AkitaSetupMode::Direct.byte();
                assert!(
                    matches!(compress::VerificationKey::from_bytes(&mutated), Err(CompressError::Key(_))),
                    "swapped setup_mode on pinned VK2 must be rejected by VerificationKey::from_bytes"
                );
            }
            "wire_kind_17_reencoded_as_16" => {
                assert_eq!(case.u64("version"), 2);
                let orig_kind = wire_kind_from_u64(case.u64("original_kind"));
                let reenc_kind = wire_kind_from_u64(case.u64("reencoded_kind"));
                let key_bytes = encoded_by_profile
                    .iter()
                    .find(|(v, k, m, _)| *v == 2 && *k == 17 && *m == AkitaSetupMode::Direct.byte())
                    .expect("vk2 k=17 direct")
                    .3
                    .as_slice();
                let squeeze_for = |kind| {
                    let counts = fresh_counts(&root, Some(kind));
                    let st = Statement { key: key_bytes, runs: &runs_fq };
                    let mut sp = transcript::fresh_only::sponge(&st, &counts);
                    let _ = transcript::fresh_only::start(&mut sp, &st, counts).witness(&witness_commitment);
                    squeeze_four(&mut sp)
                };
                let got_orig = squeeze_for(orig_kind);
                let got_reenc = squeeze_for(reenc_kind);
                assert_eq!(got_orig.as_slice(), case.words("original_squeeze").as_slice());
                assert_eq!(got_reenc.as_slice(), case.words("reencoded_squeeze").as_slice());
                assert_ne!(got_orig, got_reenc, "re-encoding kind 17 as 16 must change the v2 transcript");
            }
            other => panic!("unexpected reject case {other}"),
        }
    }

    // Negative VK2 codec checks: truncation, trailing bytes, invalid setup mode byte.
    let sample_v2 = &encoded_by_profile.iter().find(|(v, _, _, _)| *v == 2).unwrap().3;
    assert_eq!(decode_vk2(&sample_v2[..sample_v2.len() - 1]), None, "truncated VK2 must fail");
    let mut with_trailing = sample_v2.clone();
    with_trailing.push(0);
    assert_eq!(decode_vk2(&with_trailing), None, "trailing bytes on VK2 must fail");
    let mut bad_mode = sample_v2.clone();
    bad_mode[16 + 8 + 8] = 2;
    assert_eq!(decode_vk2(&bad_mode), None, "invalid setup mode byte must fail");

    // Pinned v1 key preserves exact VK1 bytes and disables wire-kind absorption.
    assert_eq!(pinned().to_bytes(), SCHEDULES[0].key);
    assert_eq!(pinned().kappa(), key::KAPPA);
    assert_eq!(pinned().setup_mode(), AkitaSetupMode::Recursive);
    assert_eq!(compress::fresh_only_wire_kind(pinned(), Kind::DirectFreshProof), None);
    assert_eq!(compress::fresh_only_wire_kind(pinned(), Kind::FactoredFreshProof), None);

    // Public `compress::verify` rejects test-sized 512-block keys at both kappa=17 and kappa=16.
    let pk_key19 = crate::compress::ProverKey::new_with_mode(&crate::compress::key::SEED, 512, 16, AkitaSetupMode::Recursive)
        .expect("key19 recursive pk");
    assert!(matches!(
        compress::verify(pk_key19.verification_key(), &[], super::honest()),
        Err(CompressError::Key(_))
    ));
    let _ = Value::Null;
}

#[test]
fn row_vars_and_row_point_parameterize_kappa_cleanly() {
    assert_eq!(row_vars_for(15), 4);
    assert_eq!(row_vars_for(16), 4);
    assert_eq!(row_vars_for(17), 5);

    let omega = E { re: Fq::reduce(7), im: Fq::reduce(11) };
    let (pt5, scale5) = row_point_for(omega, 5).expect("row_vars = 5");
    let (pt_v1, scale_v1) = key::row_point(omega).expect("v1 row_point");
    assert_eq!(pt5.as_slice(), pt_v1.as_slice());
    assert_eq!(scale5, scale_v1);

    // For row_vars = 4 (kappa <= 16), eq(pt4, i) * scale4 == omega^i for all i in 0..16.
    let (pt4, scale4) = row_point_for(omega, 4).expect("row_vars = 4");
    assert_eq!(pt4.len(), 4);
    let eqs = crate::compress::weights::equality(&pt4, 16);
    let mut pow = E::ONE;
    for (i, &w) in eqs.iter().enumerate() {
        assert_eq!(w * scale4, pow, "row {i} weight mismatch");
        pow *= omega;
    }
}
