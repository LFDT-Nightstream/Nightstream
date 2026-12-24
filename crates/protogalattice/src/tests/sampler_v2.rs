//! Byte-exact conformance against Lean's `vectors/sampler_v2/sampler.json`
//! (`Spec/Transcript/BoundedNonce.lean`, `Proofs/Transcript/BoundedNonce.lean`,
//! `Implementation/Circuits/Gadgets/SpectralQ15.lean`, `Proofs/FPrime/ChallengeBind.lean`, DR-047).

use std::string::ToString;
use std::vec;
use std::vec::Vec;

use pgl_arith::spectral::{
    COS_Q15, Q15_SLACK_DIGITS, Q15_SPECTRAL_ROWS, SPECTRAL_ROOTS, eval32_q15, q15_slack_digits,
    q15_threshold_sq,
};
use pgl_arith::{DRAW, Fq};
use pgl_hash::bounded_nonce::{self, BoundedNonceProfile, BoundedNonceReject};
use pgl_testvec::{Case, load_json};

use super::spectral_q15::{
    failing_spectral_rows, slack_digit_col, spectral32_assignment, spectral32_ccs,
};

fn profile_for(t: u64, b: u64) -> BoundedNonceProfile {
    match (t, b) {
        (27, 8) => BoundedNonceProfile::V2_T27_B8,
        other => panic!("unexpected sampler profile {other:?}"),
    }
}

fn seed_array(case: &Case, key: &str) -> [Fq; DRAW] {
    let words = case.words(key);
    assert_eq!(words.len(), DRAW);
    core::array::from_fn(|i| Fq::from_canonical(words[i]).expect("canonical seed word"))
}

fn signed_i64s(case: &Case, key: &str) -> Vec<i64> {
    case.0[key]
        .as_array()
        .expect("array")
        .iter()
        .map(|v| v.as_i64().expect("signed int"))
        .collect()
}

#[test]
fn sampler_v2_vectors_match_lean_byte_for_byte() {
    let root = Case(load_json("sampler_v2/sampler.json"));
    assert_eq!(root.str("schema"), "pgl-vectors/sampler_v2/sampler/v1");
    assert_eq!(root.u64("slack_digits") as usize, Q15_SLACK_DIGITS);
    assert_eq!(root.u64("rows") as usize, Q15_SPECTRAL_ROWS);

    // 1. Exact DR-008 tag check.
    let expected_tag = root.words("bounded_nonce_tag");
    let actual_tag = bounded_nonce::bounded_nonce_tag();
    assert_eq!([actual_tag.0[0].get(), actual_tag.0[1].get()].as_slice(), expected_tag.as_slice());

    // 2. Exact 128-entry Q15 cosine table check.
    let expected_cos = signed_i64s(&root, "cos_q15");
    assert_eq!(expected_cos.as_slice(), COS_Q15.as_slice());

    // 3. Exact Q2.30 thresholds check.
    let thresholds = root.sub("thresholds");
    for t in [26u64, 27] {
        assert_eq!(q15_threshold_sq(t), thresholds.u64(&t.to_string()));
    }

    let ccs_t27 = spectral32_ccs(27);

    // 4. Positive cases: prover nonce search, exact sponge words, challenge coeffs,
    //    32-root Q15 evaluations, base-3 slack digits, and all 864 CCS rows.
    let accept_cases = root.list("accept_cases");
    assert!(accept_cases.len() >= 4);
    for (idx, case) in accept_cases.iter().enumerate() {
        let t = case.u64("T");
        let b = case.u64("b");
        let profile = profile_for(t, b);
        let seed = seed_array(case, "seed_words");

        let seed_bytes: Vec<u8> = seed.iter().flat_map(|w| w.get().to_le_bytes()).collect();
        assert_eq!(seed_bytes, case.hex("seed_bytes_hex"), "accept[{idx}] seed_bytes_hex");

        let (found_nonce, found_words, found_ch) =
            bounded_nonce::search(profile, seed).expect("honest nonce found");
        assert_eq!(found_nonce, case.u64("nonce"), "accept[{idx}] smallest nonce");

        let (ver_words, ver_ch) =
            bounded_nonce::verify(profile, seed, found_nonce).expect("verify accepts");
        assert_eq!(found_words, ver_words);
        assert_eq!(found_ch, ver_ch);

        let expected_words = case.words("squeezed_words");
        let actual_words: Vec<u64> = found_words.iter().map(|w| w.get()).collect();
        assert_eq!(actual_words, expected_words, "accept[{idx}] squeezed_words");

        let expected_coeffs = case.challenge("coeffs");
        let actual_coeffs = found_ch.centred_coeffs();
        assert_eq!(
            actual_coeffs.map(i64::from),
            expected_coeffs,
            "accept[{idx}] challenge coeffs"
        );

        let (re, im, sq) = eval32_q15(&actual_coeffs);
        assert_eq!(re.as_slice(), signed_i64s(case, "eval32_re").as_slice(), "accept[{idx}] re");
        assert_eq!(im.as_slice(), signed_i64s(case, "eval32_im").as_slice(), "accept[{idx}] im");
        assert_eq!(sq.as_slice(), case.words("eval32_sq").as_slice(), "accept[{idx}] sq");
        assert_eq!(sq.iter().copied().max().unwrap(), case.u64("max_eval32_sq"));

        let bound = profile.threshold_sq();
        let expected_slack = case.word_lists("slack_digits_32");
        assert_eq!(expected_slack.len(), SPECTRAL_ROOTS);
        for k in 0..SPECTRAL_ROOTS {
            let got = q15_slack_digits(sq[k], bound).expect("slack digits");
            let exp: Vec<u8> = expected_slack[k].iter().map(|&d| d as u8).collect();
            assert_eq!(got.as_slice(), exp.as_slice(), "accept[{idx}] slack root {k}");
        }

        let z = spectral32_assignment(&found_ch, t).expect("honest CCS assignment");
        assert!(case.bool("rows_hold"));
        assert_eq!(failing_spectral_rows(&ccs_t27, &z), Vec::<usize>::new(), "accept[{idx}] 864 CCS rows");
    }

    // 5. All 4 isolated negative cases.
    let reject_cases = root.list("reject_cases");
    assert_eq!(reject_cases.len(), 4);
    for case in &reject_cases {
        let name = case.str("name");
        let t = case.u64("T");
        let b = case.u64("b");
        let profile = profile_for(t, b);
        let seed = seed_array(case, "seed_words");
        let nonce = case.u64("nonce");

        match name {
            "high_norm_nonce_t27" => {
                let err = bounded_nonce::verify(profile, seed, nonce).expect_err("must reject high norm");
                assert_eq!(
                    err,
                    BoundedNonceReject::SpectralNormExceeded {
                        root: case.u64("root_index") as usize,
                        eval_sq: case.u64("eval32_sq"),
                        bound: profile.threshold_sq(),
                    },
                    "{name}"
                );
                let (_, ch) = bounded_nonce::draw(seed, Fq::from_canonical(nonce).unwrap());
                assert!(spectral32_assignment(&ch, t).is_none(), "{name} cannot build Q15 witness");
            }
            "nonce_out_of_range" => {
                let err = bounded_nonce::verify(profile, seed, nonce).expect_err("must reject out-of-range nonce");
                assert_eq!(
                    err,
                    BoundedNonceReject::NonceOutOfRange {
                        nonce,
                        limit: profile.nonce_limit(),
                    }
                );
                // Control: raw draw itself passes Q15 and all 864 spectral CCS rows, while the
                // 8-bit nonce-range recomposition row fails in isolation.
                let (_, ch) = bounded_nonce::draw(seed, Fq::from_canonical(nonce).unwrap());
                assert!(pgl_arith::spectral::passes_q15(&ch, t));
                let z = spectral32_assignment(&ch, t).expect("spectral rows hold");
                assert!(case.words("failed_spectral_rows").is_empty(), "{name}: expected 0 failed spectral rows in vector");
                assert!(failing_spectral_rows(&ccs_t27, &z).is_empty(), "{name}: honest Q15 assignment must satisfy all 864 rows");
                let mut tampered_z = z.clone();
                let slack0 = crate::tests::spectral_q15::slack_digit_col(0, 0);
                tampered_z[slack0] += Fq::ONE;
                assert!(
                    !failing_spectral_rows(&ccs_t27, &tampered_z).is_empty(),
                    "{name}: tampering a Q15 slack coordinate must violate at least one spectral CCS row"
                );
                let bits: Vec<u64> = (0..b).map(|i| (nonce >> i) & 1).collect();
                assert_eq!(bits, case.words("nonce_bits"));
                let mut failed_range = Vec::new();
                for (i, &bit) in bits.iter().enumerate() {
                    if bit * (bit.wrapping_sub(1)) != 0 {
                        failed_range.push(i as u64);
                    }
                }
                let recomposed: u64 = bits.iter().enumerate().map(|(i, &bit)| bit << i).sum();
                if recomposed != nonce {
                    failed_range.push(b);
                }
                assert_eq!(failed_range, case.words("failed_range_rows"));
            }
            "transcript_seed_mismatch" => {
                let (orig_words, orig_ch) =
                    bounded_nonce::verify(profile, seed, nonce).expect("original draw valid");
                let altered_seed = seed_array(case, "altered_seed_words");
                let err = bounded_nonce::verify(profile, altered_seed, nonce)
                    .expect_err("stale nonce under altered seed must be rejected by Q15");
                assert_eq!(
                    err,
                    BoundedNonceReject::SpectralNormExceeded {
                        root: case.u64("root_index") as usize,
                        eval_sq: case.u64("eval32_sq"),
                        bound: profile.threshold_sq(),
                    }
                );
                let (alt_words, alt_ch) =
                    bounded_nonce::draw(altered_seed, Fq::from_canonical(nonce).unwrap());
                assert_ne!(orig_words, alt_words);
                assert_ne!(orig_ch, alt_ch);
                let exp_alt_words = case.words("recomputed_squeezed_words");
                assert_eq!(alt_words.iter().map(|w| w.get()).collect::<Vec<_>>(), exp_alt_words);
                assert_eq!(alt_ch.centred_coeffs().map(i64::from), case.challenge("recomputed_coeffs"));
                assert!(spectral32_assignment(&alt_ch, t).is_none());
            }
            "forged_q15_slack_row" => {
                let (_, ch) = bounded_nonce::verify(profile, seed, nonce).expect("honest draw valid");
                let mut z = spectral32_assignment(&ch, t).expect("honest witness");
                assert_eq!(failing_spectral_rows(&ccs_t27, &z), Vec::<usize>::new());

                let root_idx = case.u64("root_index") as usize;
                let digit_idx = case.u64("digit_index") as usize;
                let col = slack_digit_col(root_idx, digit_idx);
                assert_eq!(z[col].get(), case.u64("original_digit"));
                z[col] = Fq::from_canonical(case.u64("forged_digit")).unwrap();

                let failed = failing_spectral_rows(&ccs_t27, &z);
                assert_eq!(failed, vec![case.u64("row_index") as usize]);

                // Also verify a non-ternary digit (3) triggers its own ternary gate row (27*k + 2 + i).
                z[col] = Fq::from_canonical(3).unwrap();
                let failed_non_ternary = failing_spectral_rows(&ccs_t27, &z);
                assert!(failed_non_ternary.contains(&(27 * root_idx + 2 + digit_idx)));
            }
            other => panic!("unexpected reject case {other}"),
        }
    }
}

#[test]
fn bounded_nonce_search_returns_none_when_all_candidates_exhausted() {
    let tight = BoundedNonceProfile { threshold_t: 1, nonce_bits: 2 };
    let seed = [Fq::ZERO; DRAW];
    assert!(bounded_nonce::search(tight, seed).is_none());
    for nonce in 0..tight.nonce_limit() {
        assert!(matches!(
            bounded_nonce::verify(tight, seed, nonce),
            Err(BoundedNonceReject::SpectralNormExceeded { .. })
        ));
    }
}
