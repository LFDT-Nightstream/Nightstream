//! Differential conformance against Lean's `vectors/sumcheck_refinement/vectors.json`.

use std::vec::Vec;

use pgl_arith::{D, E, Fq};
use pgl_testvec::{Case, load_json};

use super::{e, es, fq, row_ccs};
use crate::circuit::ccs::Cell;
use crate::circuit::ccs::shape::Profile;
use crate::compress::key::{SEED, coordinates};
use crate::compress::layout::Slice;
use crate::compress::sumcheck::{
    LookupSlice, StructuredLookup, fast_path_block_vars, prove_key_product, prove_product,
    prove_structured, weighted_lanes,
};
use crate::compress::transcript::Rounds;
use crate::folding::sumcheck::direct::DirectFresh;
use crate::folding::{LaneSetup, Layout, Span};
use crate::support::backend::{Reason, Secret, SecretVec};
use crate::support::commitment::KeySpec;
use crate::support::prover::ProveError;
use crate::support::sumcheck::eval;

struct Fixed<'a>(&'a [E]);

impl<const W: usize> Rounds<W> for Fixed<'_> {
    fn round(&mut self, _: &[E; W]) -> E {
        let (challenge, rest) = self.0.split_first().expect("fixed challenge");
        self.0 = rest;
        *challenge
    }
}

fn load_suite() -> Case {
    let root = Case(load_json("sumcheck_refinement/vectors.json"));
    assert_eq!(root.str("schema"), "pgl-vectors/sumcheck_refinement/v1");
    root
}

fn es_matrix(case: &Case, key: &str) -> Vec<Vec<E>> {
    case.0[key]
        .as_array()
        .expect("matrix")
        .iter()
        .map(|row| {
            row.as_array()
                .expect("row")
                .iter()
                .map(|value| {
                    let pair = value.as_array().expect("E pair");
                    E { re: fq(pair[0].as_u64().unwrap()), im: fq(pair[1].as_u64().unwrap()) }
                })
                .collect()
        })
        .collect()
}

fn round_array<const W: usize>(case: &Case, key: &str) -> Vec<[E; W]> {
    es_matrix(case, key)
        .into_iter()
        .map(|row| row.try_into().expect("round width"))
        .collect()
}

fn check_main_case(case: &Case, deferred: bool, expect_fast_path: bool) {
    let n = case.u64("n") as usize;
    let block_vars = case.u64("block_vars") as usize;
    let witness: Vec<Fq> = case.words("witness").into_iter().map(fq).collect();
    let weights: Vec<Vec<E>> = es_matrix(case, "weights");
    let challenges = es(case, "challenges");
    let claim = e(case, "claim");
    let expected_rounds = round_array::<4>(case, "rounds");
    let expected_witness = e(case, "witness_value");
    let expected_final = e(case, "final_value");
    let beta = es(case, "beta");
    let inverse = es(case, "inverse");
    let scaled = es(case, "scaled");
    let codes: Vec<u16> = case.words("codes").into_iter().map(|c| c as u16).collect();

    let slices: Vec<LookupSlice<'_>> = case
        .list("slices")
        .into_iter()
        .filter(|s| s.bool("lookup"))
        .map(|s| LookupSlice {
            slice: Slice { offset: s.u64("offset") as usize, vars: s.u64("vars") as usize },
            beta: &beta[..s.u64("vars") as usize],
            xi: e(&s, "xi"),
            lambda: e(&s, "lambda"),
            inverse: inverse.clone(),
            scaled: scaled.clone(),
        })
        .collect();

    let lookup = StructuredLookup { codes: &codes, slices };
    assert_eq!(
        fast_path_block_vars(&witness, &weights, &lookup, n, deferred),
        expect_fast_path.then_some(block_vars),
    );

    let (got_rounds, got_point, got_witness) = prove_structured(
        &mut Fixed(&challenges),
        &witness,
        weights,
        lookup,
        claim,
        n,
        deferred,
        |_, _| {},
        &[],
    );
    assert_eq!(got_point, challenges);
    assert_eq!(got_rounds, expected_rounds);
    assert_eq!(got_witness, expected_witness);
    let last_eval = eval(got_rounds.last().expect("last round"), *challenges.last().expect("last challenge"));
    assert_eq!(last_eval, expected_final);
}

#[test]
fn separable_key_product_vectors_match_lean() {
    let root = load_suite();
    let key_case = root.sub("separable_key_product");
    let l = key_case.u64("l") as usize;
    let b = key_case.u64("b") as usize;
    let key_n = key_case.u64("n") as usize;
    assert_eq!((l, l + b), (D.trailing_zeros() as usize, key_n));

    let values = es(&key_case, "values");
    let form: [E; D] = es(&key_case, "form").try_into().expect("64 form entries");
    let blocks = es(&key_case, "blocks");
    assert_eq!(blocks.len(), 1 << b);
    let expected_lanes: [E; D] = es(&key_case, "lanes").try_into().expect("64 lanes");
    let key_challenges = es(&key_case, "challenges");
    let key_claim = e(&key_case, "claim");
    let expected_key_rounds = round_array::<3>(&key_case, "rounds");
    let expected_key_final = e(&key_case, "final_value");
    let expected_key_witness = e(&key_case, "witness_value");

    let words: Vec<[u64; 2]> = values.iter().copied().map(coordinates).collect();
    let got_lanes = weighted_lanes(&words, &blocks);
    assert_eq!(got_lanes, expected_lanes);

    let mut transcript = Fixed(&key_challenges);
    let product = |v, w, c, rounds| prove_product(&mut transcript, v, w, c, rounds);
    let (got_rounds, got_point, got_witness) =
        prove_key_product(product, words, &got_lanes, &form, blocks.clone(), key_claim, key_n);
    assert_eq!(got_point, key_challenges);
    assert_eq!(got_rounds, expected_key_rounds);
    assert_eq!(got_witness, expected_key_witness);
    assert_eq!(
        eval(got_rounds.last().expect("last key round"), *key_challenges.last().expect("last key challenge")),
        expected_key_final
    );

    let dense_weights: Vec<E> = blocks.iter().flat_map(|&blk| form.map(|f| f * blk)).collect();
    let dense = prove_product(&mut Fixed(&key_challenges), values, dense_weights, key_claim, key_n);
    assert_eq!((got_rounds, got_point, got_witness), dense);
}

#[test]
fn structured_main_and_tiles_vectors_match_lean() {
    let root = load_suite();
    check_main_case(&root.sub("structured_main"), false, true);
    check_main_case(&root.sub("structured_tiles"), false, true);
}

#[test]
fn multi_slice_deferred_lean_window_matches_dense_rust_rounds() {
    let root = load_suite();
    check_main_case(&root.sub("multi_slice_deferred"), true, false);
}

#[test]
fn direct_fresh_phase_vectors_match_lean() {
    let root = load_suite();
    let df_case = root.sub("direct_fresh_phase");
    let df_n = df_case.u64("n") as usize;
    let m = df_case.u64("m") as usize;
    let degree = df_case.u64("degree") as usize;
    let state_width = df_case.u64("state_width") as usize;
    let lanes: Vec<bool> = df_case.0["lane"]
        .as_array()
        .expect("lane flags")
        .iter()
        .map(|v| v.as_bool().expect("bool"))
        .collect();
    assert_eq!(lanes.len(), m);
    let assignments = df_case.word_lists("assignments");
    let raw_mats = df_case.0["matrices"].as_array().expect("matrices");
    let alpha = es(&df_case, "alpha");
    let gamma = e(&df_case, "gamma");
    let beta = e(&df_case, "beta");
    let df_challenges = es(&df_case, "challenges");
    let expected_full = es_matrix(&df_case, "full_rounds");
    let expected_tails = es_matrix(&df_case, "quotient_tails");
    let expected_final_vals = es_matrix(&df_case, "final_values");
    let expected_df_final = e(&df_case, "final_value");

    let setups: Vec<LaneSetup> = lanes
        .iter()
        .enumerate()
        .map(|(idx, &has_lane)| {
            let mats: Vec<Vec<Cell>> = raw_mats[idx]
                .as_array()
                .expect("4 matrices")
                .iter()
                .map(|mat| {
                    mat.as_array()
                        .expect("cells")
                        .iter()
                        .map(|c| {
                            let arr = c.as_array().expect("cell");
                            Cell {
                                row: arr[0].as_u64().unwrap() as u32,
                                col: arr[1].as_u64().unwrap() as u32,
                                val: fq(arr[2].as_u64().unwrap()),
                            }
                        })
                        .collect()
                })
                .collect();
            let ccs = row_ccs(1 << df_n, mats, state_width);
            let layout = if has_lane {
                Layout::from_spans(1 << df_n, 1 << df_n, 41, 3, &[Span::Lane; 13]).unwrap()
            } else {
                Layout::from_spans(1 << df_n, 1 << df_n, 41, 1 << df_n, &[]).unwrap()
            };
            LaneSetup::new(ccs, layout, Profile::V1, KeySpec::Seed(SEED)).unwrap()
        })
        .collect();
    assert!(setups.iter().all(|s| s.direct_fresh_degree() == degree));

    let instances: Vec<DirectFresh<'_>> = setups
        .iter()
        .zip(&assignments)
        .map(|(setup, z_words)| {
            let z = SecretVec::from_secrets(z_words.iter().map(|&w| Secret::new(fq(w))).collect());
            DirectFresh::new(setup, z).expect("DirectFresh instance")
        })
        .collect();
    let batch: Vec<&DirectFresh<'_>> = instances.iter().collect();

    let mut got_full = Vec::with_capacity(df_n);
    let mut got_tails = Vec::with_capacity(df_n);
    let mut r_idx = 0usize;
    let (got_rho, got_vals) = DirectFresh::batched_sumcheck(&batch, &alpha, gamma, beta, &mut |full, tail| {
        got_full.push(full.to_vec());
        got_tails.push(tail.to_vec());
        let r = df_challenges[r_idx];
        r_idx += 1;
        r
    })
    .expect("DirectFresh::batched_sumcheck");

    assert_eq!(got_rho, df_challenges);
    assert_eq!(got_full, expected_full);
    assert_eq!(got_tails, expected_tails);
    assert_eq!(
        eval(got_full.last().expect("last df round"), *df_challenges.last().expect("last df challenge")),
        expected_df_final
    );
    let plain_vals: Vec<Vec<E>> = got_vals.into_iter().map(|v| v.declassify(Reason::Claims)).collect();
    assert_eq!(plain_vals, expected_final_vals);

    let mut bad_z_words = assignments[0].clone();
    bad_z_words[3] = (bad_z_words[3] + 2) % pgl_arith::Q;
    let bad_z = SecretVec::from_secrets(bad_z_words.iter().map(|&w| Secret::new(fq(w))).collect());
    let bad_inst = DirectFresh::new(&setups[0], bad_z).expect("bad DirectFresh");
    let bad_res = DirectFresh::batched_sumcheck(&[&bad_inst], &alpha, gamma, beta, &mut |_, _| E::ONE);
    assert_eq!(bad_res.map(drop), Err(ProveError::RoundSum));
}
