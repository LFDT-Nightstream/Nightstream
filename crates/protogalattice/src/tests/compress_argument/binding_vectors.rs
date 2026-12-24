//! Byte-exact conformance against Lean's `vectors/compression_v2_binding/binding.json`
//! (`Implementation/Compression/Key/Binding.lean`, `Proofs/Compression/Key/Binding.lean`,
//! `Proofs/Compression/Files/WireKind.lean`).

use std::collections::BTreeSet;
use std::vec;
use std::vec::Vec;

use pgl_arith::{E, Fq};
use pgl_hash::{Hash, Role};
use pgl_testvec::{Case, load_json};

use super::pinned;
use crate::compress::akita::SCHEDULES;
use crate::compress::key::{self, DecodedVk2, decode_vk2, encode_vk1, encode_vk2, row_point_for, row_vars_for};
use crate::compress::transcript::{self, FreshCounts, Statement, byte_words};
use crate::compress::{self, AkitaSetupMode, CompressError};
use crate::support::wire::{FormatError, Kind, Reader};

/// DR-034's direct proof, which Lean's `DirectFile.freshOnlyStart` still names and Rust retired
/// (`support::wire`).
const RETIRED_DIRECT_FRESH: u64 = 16;
const FACTORED_FRESH: u64 = Kind::FactoredFreshProof as u64;

fn assert_no_decoder_reads(kind_byte: u8) {
    for kind in [Kind::CompressedFinalProof, Kind::FactoredFreshProof] {
        assert_eq!(Reader::header(&[b'P', b'G', b'L', kind_byte, 2], kind).err(), Some(FormatError::Header), "kind {kind_byte} read as {kind:?}");
    }
}

fn fresh_only_squeeze(root: &Case, key: &[u8], runs: &[Vec<Fq>], witness: &[u8], wire_kind: Option<Kind>) -> [u64; 4] {
    let counts = fresh_counts(root, wire_kind);
    let statement = Statement { key, runs };
    let mut sponge = transcript::fresh_only::sponge(&statement, &counts);
    let _ = transcript::fresh_only::start(&mut sponge, &statement, counts).witness(witness);
    squeeze_four(&mut sponge)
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

        let wire_kind = (version == 2).then_some(Kind::FactoredFreshProof);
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
    assert_eq!(wire_cases.len(), 2);
    let mut v1_factored = None;
    let mut v2_factored = None;
    for case in &wire_cases {
        let version = case.u64("version");
        let kind = case.u64("wire_kind");
        let key_bytes = case.hex("encoded_hex");
        let expected_squeeze = case.words("squeeze");
        let absorbed = match (version, kind) {
            (1, FACTORED_FRESH) => None,
            (2, FACTORED_FRESH) => Some(Kind::FactoredFreshProof),
            other => panic!("unexpected wire kind case {other:?}"),
        };
        let got_squeeze = fresh_only_squeeze(&root, &key_bytes, &runs_fq, &witness_commitment, absorbed);
        assert_eq!(got_squeeze.as_slice(), expected_squeeze.as_slice(), "wire_kind squeeze mismatch for v{version} kind {kind}");
        if version == 1 {
            v1_factored = Some(got_squeeze);
        } else {
            v2_factored = Some(got_squeeze);
        }
    }
    assert_ne!(v1_factored.expect("v1 kind 17"), v2_factored.expect("v2 kind 17"), "v1 and v2 fresh-only starts must differ");
    assert_no_decoder_reads(RETIRED_DIRECT_FRESH as u8);

    let reject_cases = root.list("reject_cases");
    assert_eq!(reject_cases.len(), 4);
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
                let run_squeeze = |key_bytes: &[u8]| fresh_only_squeeze(&root, key_bytes, &runs_fq, &witness_commitment, Some(Kind::FactoredFreshProof));
                let got_original = run_squeeze(&expected);
                let got_swapped = run_squeeze(&encoded);
                assert_eq!(got_original.as_slice(), case.words("original_squeeze").as_slice(), "original VK2 squeeze must match Lean byte-for-byte");
                assert_eq!(got_swapped.as_slice(), case.words("swapped_squeeze").as_slice(), "swapped-kappa VK2 squeeze must match Lean byte-for-byte");
                assert_ne!(got_original, got_swapped, "swapped kappa in VK2 must separate transcript squeeze");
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
    assert_eq!(compress::fresh_only_wire_kind(pinned()), None);

    // Public `compress::verify` rejects test-sized 512-block keys at both kappa=17 and kappa=16.
    for kappa in [17usize, 16] {
        let pk_key19 = crate::compress::ProverKey::new_with_mode(&crate::compress::key::SEED, 512, kappa, AkitaSetupMode::Recursive)
            .expect("key19 recursive pk");
        assert!(matches!(
            compress::verify(pk_key19.verification_key(), &[], super::honest()),
            Err(CompressError::Key(_))
        ));
    }
}

#[test]
fn row_vars_and_row_point_parameterize_kappa_cleanly() {
    assert_eq!(row_vars_for(15), 4);
    assert_eq!(row_vars_for(16), 4);
    assert_eq!(row_vars_for(17), 5);

    let omega = E { re: Fq::reduce(7), im: Fq::reduce(11) };
    let (pt5, scale5) = row_point_for(omega, 5).expect("row_vars = 5");
    assert_eq!(pt5.len(), 5);
    let eqs5 = crate::compress::weights::equality(&pt5, 17);
    let mut pow5 = E::ONE;
    for (i, &w) in eqs5.iter().enumerate() {
        assert_eq!(w * scale5, pow5, "v1 row {i} weight mismatch");
        pow5 *= omega;
    }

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
