#![allow(non_snake_case)]

use neo_ajtai::Commitment;
use neo_ccs::{poly::SparsePoly, poly::Term, CcsStructure, CeClaim, Mat};
use neo_math::{D, F, K};
use neo_params::NeoParams;
use neo_reductions::api::{
    dec_children_with_commit, dec_children_with_commit_superneo_cached_from_trusted_split_digits,
    dec_children_with_commit_superneo_cached_with_digit_flags, rlc_public, rlc_public_matches, rlc_with_commit,
    rlc_with_commit_refs_and_resident_witness, verify_dec_public, DecOutcome, FoldingMode,
};
use neo_reductions::common::{
    compute_v1_2_evaluations_from_z_and_r, left_mul_acc, project_x_from_witness_mat, rot_rhos_to_mats,
    sample_rot_rhos_n_typed, split_b_matrix_k, split_b_matrix_k_with_nonzero_flags,
    validate_packed_witness_dec_representable, RotRing,
};
use neo_reductions::superneo_eval::build_superneo_eval_cache;
use neo_transcript::Poseidon2Transcript;
use p3_field::PrimeCharacteristicRing;

fn k(v: u64) -> K {
    K::from(F::from_u64(v))
}

#[test]
fn packed_signed_unit_range_validation_matches_dense_semantics() {
    let params = NeoParams::nightstream_p64_k14();
    let neg_one = F::ZERO - F::ONE;
    let values = (0..D)
        .map(|index| match index % 3 {
            0 => F::ZERO,
            1 => F::ONE,
            _ => neg_one,
        })
        .collect::<Vec<_>>();
    let dense = Mat::from_row_major(D, 1, values.clone());
    let signs = (0..D)
        .map(|index| [0, 1, -1][index % 3])
        .collect::<Vec<i8>>();
    let compact = Mat::<F>::compact_signed_unit_from_column_major_prefix(D, 1, &signs).unwrap();
    let zero = Mat::virtual_constant(D, 1, F::ZERO);

    validate_packed_witness_dec_representable(&params, &dense, D, "dense").expect("dense signed units");
    validate_packed_witness_dec_representable(&params, &compact, D, "compact").expect("compact signed units");
    validate_packed_witness_dec_representable(&params, &zero, D, "constant").expect("constant zero");

    let mut invalid = Mat::zero(D, 1, F::ZERO);
    invalid[(0, 0)] = F::from_u64(1u64 << 60);
    assert!(validate_packed_witness_dec_representable(&params, &invalid, D, "invalid").is_err());
}

fn build_structure(n: usize, m: usize) -> CcsStructure<F> {
    let m0 = Mat::identity(n);
    let mut m1 = Mat::zero(n, m, F::ZERO);
    for r in 0..n {
        m1[(r, (r + 1) % m)] = F::ONE;
    }
    let f = SparsePoly::new(
        2,
        vec![
            Term {
                coeff: F::ONE,
                exps: vec![1, 0],
            },
            Term {
                coeff: F::ONE,
                exps: vec![0, 1],
            },
        ],
    );
    CcsStructure::new(vec![m0, m1], f).expect("valid CCS structure")
}

#[test]
fn dense_range_validation_reports_the_first_failing_column() {
    let params = NeoParams::nightstream_p64_k14();
    let cols = 4096;
    let mut witness = Mat::zero(D, cols, F::ZERO);
    for col in [150_003, 70_001] {
        witness[(col % D, col / D)] = F::from_u64(1u64 << 60);
    }
    let error = validate_packed_witness_dec_representable(&params, &witness, D * cols, "dense").unwrap_err();
    assert!(error.to_string().contains("carrier_col=70001 "), "{error}");
}

fn build_wide_structure(n: usize, m: usize) -> CcsStructure<F> {
    let mut m0 = Mat::zero(n, m, F::ZERO);
    for r in 0..n {
        m0[(r, r)] = F::ONE;
    }
    let mut m1 = Mat::zero(n, m, F::ZERO);
    for r in 0..n {
        m1[(r, (r + 1) % m)] = F::ONE;
    }
    let f = SparsePoly::new(
        2,
        vec![
            Term {
                coeff: F::ONE,
                exps: vec![1, 0],
            },
            Term {
                coeff: F::ONE,
                exps: vec![0, 1],
            },
        ],
    );
    CcsStructure::new(vec![m0, m1], f).expect("valid wide CCS structure")
}

fn make_z(seed: u64, m: usize) -> Mat<F> {
    assert!(m.is_multiple_of(D), "SuperNeo-only test requires m divisible by D");
    let cols = m / D;
    let mut data = Vec::with_capacity(D * cols);
    for rho in 0..D {
        for blk in 0..cols {
            let c = blk * D + rho;
            data.push(F::from_u64(seed + (rho as u64) * 11 + (c as u64) * 17 + 1));
        }
    }
    Mat::from_row_major(D, cols, data)
}

fn make_sparse_signed_unit_z(seed: usize, m: usize) -> Mat<F> {
    assert!(m.is_multiple_of(D), "SuperNeo-only test requires m divisible by D");
    let cols = m / D;
    let mut out = Mat::zero(D, cols, F::ZERO);
    let neg_one = F::ZERO - F::ONE;
    for col in 0..cols {
        let row = (seed + col * 7) % D;
        out[(row, col)] = if (seed + col).is_multiple_of(2) {
            F::ONE
        } else {
            neg_one
        };
    }
    out
}

fn make_commitment(seed: u64) -> Commitment {
    let mut c = Commitment::zeros(1);
    c.data_mut()[0] = F::from_u64(seed);
    c
}

fn scale_commitment(c: &Commitment, scale: F) -> Commitment {
    let mut out = c.clone();
    for v in out.data_mut().iter_mut() {
        *v *= scale;
    }
    out
}

fn add_commitments(a: &Commitment, b: &Commitment) -> Commitment {
    let mut out = a.clone();
    out.add_inplace(b);
    out
}

fn mix_commitments_from_rhos(rhos: &[Mat<F>], commits: &[Commitment]) -> Commitment {
    let mut acc = Commitment::zeros(commits[0].kappa());
    for (rho, c) in rhos.iter().zip(commits.iter()) {
        for lane in 0..c.kappa() {
            for row in 0..D {
                for coefficient in 0..D {
                    acc.data_mut()[lane * D + row] += rho[(row, coefficient)] * c.data()[lane * D + coefficient];
                }
            }
        }
    }
    acc
}

fn combine_commitments_b_pows(commits: &[Commitment], b: u32) -> Commitment {
    let mut acc = Commitment::zeros(commits[0].kappa());
    let mut pow = F::ONE;
    let bF = F::from_u64(b as u64);
    for c in commits {
        let term = scale_commitment(c, pow);
        acc = add_commitments(&acc, &term);
        pow *= bF;
    }
    acc
}

fn typed_rhos(params: &NeoParams, rhos: &[Mat<F>]) -> Vec<neo_reductions::api::RotRho> {
    neo_reductions::api::rot_rhos_from_mats(params, rhos, "rlc_dec_k_gt1:test rhos").expect("typed rhos")
}

fn v1_2_test_transcript(domain: &[u8]) -> Poseidon2Transcript {
    let mut transcript = Poseidon2Transcript::new_v1_2();
    let domain_fields = domain
        .iter()
        .map(|byte| F::from_u64(u64::from(*byte)))
        .collect::<Vec<_>>();
    transcript.absorb_v1_2(&domain_fields);
    transcript
}

fn sampled_rhos(params: &NeoParams, count: usize, alternate: bool) -> (Vec<neo_reductions::api::RotRho>, Vec<Mat<F>>) {
    let domain: &'static [u8] = if alternate {
        b"rlc_dec_k_gt1/alternate"
    } else {
        b"rlc_dec_k_gt1/primary"
    };
    let mut transcript = v1_2_test_transcript(domain);
    let typed = sample_rot_rhos_n_typed(&mut transcript, params, &RotRing::profile(), count)
        .expect("sample selected strong-set rhos");
    let matrices = rot_rhos_to_mats(&typed);
    (typed, matrices)
}

fn combine_z_with_rhos(rhos: &[Mat<F>], Zs: &[Mat<F>]) -> Mat<F> {
    let mut out = Mat::zero(D, Zs[0].cols(), F::ZERO);
    for (rho, Z) in rhos.iter().zip(Zs.iter()) {
        let mut term = Mat::zero(D, Z.cols(), F::ZERO);
        left_mul_acc(&mut term, rho, Z);
        for r in 0..D {
            for c in 0..Z.cols() {
                out[(r, c)] += term[(r, c)];
            }
        }
    }
    out
}

fn build_me_from_z(
    _params: &NeoParams,
    s: &CcsStructure<F>,
    Z: &Mat<F>,
    r: &[K],
    ell_d: usize,
    m_in: usize,
    c: Commitment,
    _aux_seed: u64,
) -> CeClaim<Commitment, F, K> {
    let evaluations = compute_v1_2_evaluations_from_z_and_r(s, Z, r, ell_d);
    let X = neo_reductions::common::project_x_from_witness_mat(Z, s.m(), m_in).expect("project X");
    CeClaim {
        adv: None,
        c,
        X,
        r: r.to_vec(),
        eval_k: evaluations.eval_k,
        eval_a: evaluations.eval_a,
        m_in,
        fold_digest: [0u8; 32],
    }
}

#[test]
fn rlc_with_commit_k4_matches_public_recompute_and_detects_rho_tamper() {
    let params = NeoParams::nightstream_p64_k14();
    let ell_d = D.next_power_of_two().trailing_zeros() as usize;
    let s = build_structure(D, D);
    let m_in = D;
    let r = vec![k(3); 6];

    let mut Zs = Vec::new();
    let mut me_inputs = Vec::new();
    for i in 0..4usize {
        let Z = make_z(1000 + i as u64 * 100, s.m());
        let c = make_commitment(2000 + i as u64);
        me_inputs.push(build_me_from_z(
            &params,
            &s,
            &Z,
            &r,
            ell_d,
            m_in,
            c,
            3000 + i as u64 * 10,
        ));
        Zs.push(Z);
    }

    let (rhos_typed, rhos) = sampled_rhos(&params, Zs.len(), false);

    let (parent, Z_mix) = rlc_with_commit(
        FoldingMode::Optimized,
        &s,
        &params,
        &rhos_typed,
        &me_inputs,
        &Zs,
        ell_d,
        mix_commitments_from_rhos,
    )
    .expect("rlc_with_commit optimized");

    let parent_public = rlc_public(&s, &params, &rhos_typed, &me_inputs, mix_commitments_from_rhos, ell_d)
        .expect("rlc_public recompute");
    assert_eq!(parent, parent_public, "public RLC recompute must match engine output");

    let witness_refs = Zs.iter().collect::<Vec<_>>();
    let (resident_parent, resident_shape) = rlc_with_commit_refs_and_resident_witness(
        FoldingMode::Optimized,
        &s,
        &params,
        &rhos_typed,
        &me_inputs,
        &witness_refs,
        ell_d,
        mix_commitments_from_rhos,
        |rho_mats, witnesses| (rho_mats.len(), witnesses.len(), witnesses[0].cols()),
    )
    .expect("resident-witness RLC");
    assert_eq!(resident_parent, parent);
    assert_eq!(resident_shape, (rhos.len(), Zs.len(), Zs[0].cols()));

    let want_Z_mix = combine_z_with_rhos(&rhos, &Zs);
    assert_eq!(Z_mix, want_Z_mix, "Z_mix must equal Σ ρ_i · Z_i");

    let (rhos_tampered_typed, _) = sampled_rhos(&params, Zs.len(), true);
    let parent_tampered = rlc_public(
        &s,
        &params,
        &rhos_tampered_typed,
        &me_inputs,
        mix_commitments_from_rhos,
        ell_d,
    )
    .expect("rlc_public tampered rho");
    assert_ne!(parent_tampered, parent, "tampered ρ must change the RLC parent");
}

#[test]
fn rlc_with_commit_sampled_rotation_rhos_matches_public_z_mix() {
    let params = NeoParams::nightstream_p64_k14();
    let ell_d = D.next_power_of_two().trailing_zeros() as usize;
    let s = build_structure(D, D);
    let m_in = D;
    let r = vec![k(31); 6];

    let mut Zs = Vec::new();
    let mut me_inputs = Vec::new();
    for i in 0..5usize {
        let Z = make_z(4_200 + i as u64 * 137, s.m());
        let c = make_commitment(5_200 + i as u64);
        me_inputs.push(build_me_from_z(
            &params,
            &s,
            &Z,
            &r,
            ell_d,
            m_in,
            c,
            6_200 + i as u64 * 11,
        ));
        Zs.push(Z);
    }

    let mut transcript = v1_2_test_transcript(b"rlc sampled rotation rho test");
    let rhos_typed =
        sample_rot_rhos_n_typed(&mut transcript, &params, &RotRing::profile(), Zs.len()).expect("sample rhos");
    let rho_mats = rot_rhos_to_mats(&rhos_typed);

    let (parent, Z_mix) = rlc_with_commit(
        FoldingMode::Optimized,
        &s,
        &params,
        &rhos_typed,
        &me_inputs,
        &Zs,
        ell_d,
        mix_commitments_from_rhos,
    )
    .expect("optimized rlc_with_commit with sampled rotation rhos");

    let want_Z_mix = combine_z_with_rhos(&rho_mats, &Zs);
    assert_eq!(
        Z_mix, want_Z_mix,
        "Z_mix must equal Σ ρ_i · Z_i for non-diagonal rotation rhos"
    );

    let parent_public =
        rlc_public(&s, &params, &rhos_typed, &me_inputs, mix_commitments_from_rhos, ell_d).expect("rlc_public");
    assert_eq!(parent, parent_public, "public RLC recompute must match engine output");
}

#[test]
fn rlc_with_commit_sparse_rotation_rhs_matches_public_z_mix() {
    let params = NeoParams::nightstream_p64_k14();
    let ell_d = D.next_power_of_two().trailing_zeros() as usize;
    let s = build_wide_structure(D, D * 512);
    let m_in = D;
    let r = vec![k(37); s.n().max(s.m()).next_power_of_two().trailing_zeros() as usize];

    let mut Zs = Vec::new();
    let mut me_inputs = Vec::new();
    for i in 0..5usize {
        let Z = make_sparse_signed_unit_z(i, s.m());
        let c = make_commitment(7_200 + i as u64);
        me_inputs.push(build_me_from_z(
            &params,
            &s,
            &Z,
            &r,
            ell_d,
            m_in,
            c,
            8_200 + i as u64 * 11,
        ));
        Zs.push(Z);
    }

    let mut transcript = v1_2_test_transcript(b"rlc sparse rotation rhs test");
    let rhos_typed =
        sample_rot_rhos_n_typed(&mut transcript, &params, &RotRing::profile(), Zs.len()).expect("sample rhos");
    let rho_mats = rot_rhos_to_mats(&rhos_typed);

    let (parent, Z_mix) = rlc_with_commit(
        FoldingMode::Optimized,
        &s,
        &params,
        &rhos_typed,
        &me_inputs,
        &Zs,
        ell_d,
        mix_commitments_from_rhos,
    )
    .expect("optimized rlc_with_commit with sparse rotation RHS");

    let want_Z_mix = combine_z_with_rhos(&rho_mats, &Zs);
    assert_eq!(
        Z_mix, want_Z_mix,
        "sparse RHS rotation fast path must equal generic Σ ρ_i · Z_i"
    );

    let parent_public =
        rlc_public(&s, &params, &rhos_typed, &me_inputs, mix_commitments_from_rhos, ell_d).expect("rlc_public");
    assert_eq!(parent, parent_public, "public RLC recompute must match engine output");
}

#[test]
fn rlc_x_projection_tracks_mixed_witness_under_rotation_rhos() {
    let params = NeoParams::nightstream_p64_k14();
    let ell_d = D.next_power_of_two().trailing_zeros() as usize;
    let s = build_structure(D, D);
    let m_in = D;
    let r = vec![k(11); 6];

    let mut Zs = Vec::new();
    let mut me_inputs = Vec::new();
    for i in 0..2usize {
        let Z = make_z(4000 + i as u64 * 100, s.m());
        let c = make_commitment(5000 + i as u64);
        me_inputs.push(build_me_from_z(
            &params,
            &s,
            &Z,
            &r,
            ell_d,
            m_in,
            c,
            6000 + i as u64 * 10,
        ));
        Zs.push(Z);
    }

    let mut transcript = v1_2_test_transcript(b"rlc_x_projection_tracks_mixed_witness_under_rotation_rhos");
    let rhos = rot_rhos_to_mats(
        &sample_rot_rhos_n_typed(&mut transcript, &params, &RotRing::profile(), 2).expect("sample rhos"),
    );
    assert!(
        rhos.iter()
            .any(|rho| (0..D).any(|row| (0..D).any(|col| row != col && rho[(row, col)] != F::ZERO))),
        "test requires at least one non-diagonal rotation rho"
    );
    let rhos_typed = typed_rhos(&params, &rhos);

    let (parent, Z_mix) = rlc_with_commit(
        FoldingMode::Optimized,
        &s,
        &params,
        &rhos_typed,
        &me_inputs,
        &Zs,
        ell_d,
        mix_commitments_from_rhos,
    )
    .expect("optimized rlc_with_commit");
    let projected = project_x_from_witness_mat(&Z_mix, s.m(), m_in).expect("project mixed witness X");

    assert_eq!(
        parent.X, projected,
        "Π_RLC public X must stay equal to the CE ring-slot projection L_in(Z_mix)"
    );
}

// Lean PublicFoldOracle.pair_extract_iff and LightBaseRecovery.checked_history.
#[test]
fn light_recovery_with_supplied_fresh_witnesses() {
    use neo_ajtai::nightstream_fprime_setup::{coefficient_block, PRODUCTION_SEED, PRODUCTION_VERIFIER_ROWS};
    use neo_math::ring::Rq;

    let mut a = Mat::zero(D, 3 * D, F::ZERO);
    let mut b = a.clone();
    let mut c = a.clone();
    for row in 0..D {
        a[(row, D + row)] = F::ONE;
        b[(row, 2 * D + row)] = F::ONE;
        c[(row, row)] = F::ONE;
    }
    let structure = neo_ccs::r1cs_to_ccs(a, b, c);
    let rows = (0..PRODUCTION_VERIFIER_ROWS)
        .map(|row| {
            (0..3)
                .map(|block| Rq(coefficient_block(&PRODUCTION_SEED, row as u32, block).map(F::from_u64)))
                .collect()
        })
        .collect();
    let key = neo_ajtai::PP::new(D, PRODUCTION_VERIFIER_ROWS as usize, 3, rows).unwrap();
    let parity: serde_json::Value = serde_json::from_str(include_str!(
        "../../../formal/nightstream-fprime/artifacts/nightstream-fprime-nebula-gate-parity-v1.json"
    ))
    .unwrap();
    let geometries = parity[3].as_array().unwrap();
    assert_eq!(geometries.len(), 4);
    for geometry in geometries {
        let invocations = geometry[5].as_u64().unwrap() * geometry[6].as_u64().unwrap();
        check_supplied_light_chain(&structure, &key, invocations - 1);
    }
}

fn check_supplied_light_chain(structure: &CcsStructure<F>, key: &neo_ajtai::PP<neo_math::ring::Rq>, depth: u64) {
    use neo_reductions::common::RotRho;

    let params = NeoParams::nightstream_p64_k14();
    let ell_d = D.trailing_zeros() as usize;
    let make_claim = |z: &Mat<F>, point: &[K], commitment: Commitment| {
        build_me_from_z(&params, structure, z, point, ell_d, D, commitment, 0)
    };
    let mut running = Mat::zero(D, key.m(), F::ZERO);
    let mut old = make_claim(
        &running,
        &vec![K::ZERO; structure.cube_variables()],
        Commitment::zeros(key.kappa()),
    );
    let mut advice = Vec::new();
    let mut first = None;
    for stage in 1..=depth {
        let point = vec![k(stage + 2); structure.cube_variables()];
        let private: Vec<_> = (0..D)
            .map(|row| {
                if (row as u64 + stage).count_ones().is_multiple_of(2) {
                    F::ONE
                } else {
                    -F::ONE
                }
            })
            .collect();
        let fresh = Mat::from_row_major(D, 3, private.iter().flat_map(|&v| [F::ONE, v, v]).collect());
        let fresh_commitment = signed_ccs_commitment(structure, &fresh);
        let claims = [
            make_claim(&fresh, &point, fresh_commitment),
            make_claim(&running, &point, old.c.clone()),
        ];
        if stage > 1 {
            assert_ne!(claims[1].eval_a, old.eval_a);
        }
        let mut transcript = v1_2_test_transcript(b"light fold recovery");
        transcript.absorb_v1_2(&[F::from_u64(stage)]);
        let [rho, other]: [RotRho; 2] = sample_rot_rhos_n_typed(&mut transcript, &params, &RotRing::profile(), 2)
            .unwrap()
            .try_into()
            .unwrap();
        assert_ne!(rho, other);
        let sources = [fresh, running];
        let fold = |weights: &[RotRho]| {
            rlc_with_commit(
                FoldingMode::Optimized,
                structure,
                &params,
                weights,
                &claims,
                &sources,
                ell_d,
                mix_commitments_from_rhos,
            )
            .unwrap()
        };
        let accepts = |weights: &[RotRho], output: &CeClaim<Commitment, F, K>| {
            rlc_public_matches(
                structure,
                &params,
                weights,
                &claims,
                output,
                mix_commitments_from_rhos,
                ell_d,
            )
            .unwrap()
        };
        let weights = [rho.clone(), RotRho::light_running_weight()];
        let other_weights = [other, RotRho::light_running_weight()];
        let (output, witness) = fold(&weights);
        let (other_output, other_witness) = fold(&other_weights);
        assert!(accepts(&weights, &output));
        assert!(accepts(&other_weights, &other_output));
        assert!(!accepts(&other_weights, &output));
        let responsive = [(&weights, &output), (&other_weights, &other_output)];
        let frozen = [(&weights, &output), (&other_weights, &output)];
        for (responses, expected_single_misses) in [(responsive, 1usize), (frozen, 2)] {
            let single = responses.map(|(challenge, response)| accepts(challenge, response) && challenge[0] != rho);
            assert_eq!(single.into_iter().filter(|won| !won).count(), expected_single_misses);
            for tries in 0..=6 {
                let misses = (0..1usize << tries)
                    .filter(|tape| !(0..tries).any(|i| single[(tape >> i) & 1]))
                    .count();
                assert_eq!(misses, expected_single_misses.pow(tries));
            }
        }
        let delta = subtract_matrix(rho.as_mat(), other_weights[0].as_mat());
        let inverse = inverse_light_rho(&delta).unwrap();
        let from_pair = apply_ring(&inverse, &subtract_matrix(&witness, &other_witness));
        assert_eq!(from_pair, sources[0]);
        let commitment = signed_ccs_commitment(structure, &from_pair);
        assert_eq!(make_claim(&from_pair, &point, commitment), claims[0]);
        let peeled = subtract_fresh(&witness, &rho, &from_pair);
        let other_peeled = subtract_fresh(&other_witness, &other_weights[0], &sources[0]);
        assert_eq!(peeled, other_peeled);
        assert_eq!(peeled, sources[1]);
        let mut wrong_reference = sources[0].clone();
        wrong_reference[(0, 0)] = F::ZERO;
        assert_ne!(neo_ajtai::commit_row_major(key, &wrong_reference), claims[0].c);
        let running_commitment = neo_ajtai::commit_row_major(key, &peeled);
        assert_eq!(make_claim(&peeled, &old.r, running_commitment), old);
        let [fresh, _] = sources;
        if stage == 1 {
            first = Some((rho, claims[0].clone()));
        } else {
            advice.push((fresh, rho, old));
        }
        old = output;
        running = witness;
    }

    for (fresh, rho, prior) in advice.into_iter().rev() {
        running = subtract_fresh(&running, &rho, &fresh);
        let commitment = neo_ajtai::commit_row_major(key, &running);
        assert_eq!(make_claim(&running, &prior.r, commitment), prior);
    }
    let (rho, claim) = first.unwrap();
    let inverse = inverse_light_rho(rho.as_mat()).unwrap();
    assert!(inverse_light_rho(&Mat::zero(D, D, F::ZERO)).is_none());
    let recovered = apply_ring(&inverse, &running);
    let opened = signed_ccs_commitment(structure, &recovered);
    assert_eq!(make_claim(&recovered, &claim.r, opened), claim);
}

fn signed_ccs_commitment(structure: &CcsStructure<F>, witness: &Mat<F>) -> Commitment {
    let columns: Vec<_> = (0..witness.cols())
        .flat_map(|column| (0..D).map(move |row| witness[(row, column)]))
        .collect();
    neo_ccs::check_ccs_rowwise_zero(structure, &columns[..D], &columns[D..]).unwrap();
    neo_ajtai::nightstream_fprime_setup::commit_production_signed_unit_prefix_matrix(witness).unwrap()
}

fn subtract_matrix(left: &Mat<F>, right: &Mat<F>) -> Mat<F> {
    let mut difference = left.clone();
    for row in 0..left.rows() {
        for col in 0..left.cols() {
            difference[(row, col)] -= right[(row, col)];
        }
    }
    difference
}

fn subtract_fresh(output: &Mat<F>, rho: &neo_reductions::common::RotRho, fresh: &Mat<F>) -> Mat<F> {
    let mut scaled = Mat::zero(D, fresh.cols(), F::ZERO);
    left_mul_acc(&mut scaled, rho.as_mat(), fresh);
    subtract_matrix(output, &scaled)
}

fn apply_ring(scalar: &neo_math::ring::Rq, witness: &Mat<F>) -> Mat<F> {
    let mut result = Mat::zero(D, witness.cols(), F::ZERO);
    for column in 0..witness.cols() {
        let data = std::array::from_fn(|i| witness[(i, column)]);
        let values = neo_math::ring::rot_apply_vec(scalar, &data);
        for (i, value) in values.into_iter().enumerate() {
            result[(i, column)] = value;
        }
    }
    result
}

fn inverse_light_rho(rho: &Mat<F>) -> Option<neo_math::ring::Rq> {
    use neo_math::ring::Rq;
    use p3_field::Field;

    let mut rows: [[F; D + 1]; D] =
        std::array::from_fn(|i| std::array::from_fn(|j| if j != D { rho[(i, j)] } else { F::from_bool(i == 0) }));
    for column in 0..D {
        let pivot = (column..D).find(|&i| rows[i][column] != F::ZERO)?;
        rows.swap(pivot, column);
        let scale = rows[column][column].inverse();
        let normalized = rows[column].map(|v| v * scale);
        for (i, row) in rows.iter_mut().enumerate() {
            if i != column {
                let factor = row[column];
                for (entry, &basis) in row.iter_mut().zip(&normalized) {
                    *entry -= factor * basis;
                }
            }
        }
        rows[column] = normalized;
    }
    let inverse = Rq(std::array::from_fn(|i| rows[i][D]));
    let scalar = Rq(std::array::from_fn(|i| rho[(i, 0)]));
    assert_eq!(scalar.mul(&inverse), Rq::one());
    Some(inverse)
}

#[test]
fn rlc_public_matches_accepts_valid_inputs_and_rejects_tampered_rhos() {
    let params = NeoParams::nightstream_p64_k14();
    let ell_d = D.next_power_of_two().trailing_zeros() as usize;
    let s = build_structure(D, D);
    let m_in = D;
    let r = vec![k(5); 6];

    let mut Zs = Vec::new();
    let mut me_inputs = Vec::new();
    for i in 0..4usize {
        let Z = make_z(2200 + i as u64 * 97, s.m());
        let c = make_commitment(3300 + i as u64);
        me_inputs.push(build_me_from_z(
            &params,
            &s,
            &Z,
            &r,
            ell_d,
            m_in,
            c,
            4400 + i as u64 * 10,
        ));
        Zs.push(Z);
    }

    let (rhos_typed, _) = sampled_rhos(&params, Zs.len(), false);
    let (parent, _) = rlc_with_commit(
        FoldingMode::Optimized,
        &s,
        &params,
        &rhos_typed,
        &me_inputs,
        &Zs,
        ell_d,
        mix_commitments_from_rhos,
    )
    .expect("optimized rlc_with_commit");

    let accepted = rlc_public_matches(
        &s,
        &params,
        &rhos_typed,
        &me_inputs,
        &parent,
        mix_commitments_from_rhos,
        ell_d,
    )
    .expect("rlc_public_matches");
    assert!(accepted, "valid inputs must satisfy the public RLC check");

    let (rhos_tampered, _) = sampled_rhos(&params, Zs.len(), true);
    let tampered = rlc_public_matches(
        &s,
        &params,
        &rhos_tampered,
        &me_inputs,
        &parent,
        mix_commitments_from_rhos,
        ell_d,
    )
    .expect("tampered rlc_public_matches");
    assert!(!tampered, "tampered rho must fail the public RLC check");
}

#[cfg(feature = "paper-exact")]
#[test]
fn rlc_with_commit_k4_optimized_matches_paper_exact() {
    let params = NeoParams::nightstream_p64_k14();
    let ell_d = D.next_power_of_two().trailing_zeros() as usize;
    let s = build_structure(D, D);
    let m_in = D;
    let r = vec![k(7); 6];

    let mut Zs = Vec::new();
    let mut me_inputs = Vec::new();
    for i in 0..4usize {
        let Z = make_z(1500 + i as u64 * 101, s.m());
        let c = make_commitment(6000 + i as u64);
        me_inputs.push(build_me_from_z(
            &params,
            &s,
            &Z,
            &r,
            ell_d,
            m_in,
            c,
            7000 + i as u64 * 10,
        ));
        Zs.push(Z);
    }

    let (rhos_typed, _) = sampled_rhos(&params, Zs.len(), false);

    let (opt_parent, opt_Z_mix) = rlc_with_commit(
        FoldingMode::Optimized,
        &s,
        &params,
        &rhos_typed,
        &me_inputs,
        &Zs,
        ell_d,
        mix_commitments_from_rhos,
    )
    .expect("optimized rlc_with_commit");

    let (paper_parent, paper_Z_mix) = rlc_with_commit(
        FoldingMode::PaperExact,
        &s,
        &params,
        &rhos_typed,
        &me_inputs,
        &Zs,
        ell_d,
        mix_commitments_from_rhos,
    )
    .expect("paper-exact rlc_with_commit");

    assert_eq!(opt_parent, paper_parent, "RLC parent mismatch between engines");
    assert_eq!(opt_Z_mix, paper_Z_mix, "RLC Z_mix mismatch between engines");
}

#[test]
fn dec_children_with_commit_fixed_arity_public_and_tamper_checks() {
    let params = NeoParams::nightstream_p64_k14();
    let ell_d = D.next_power_of_two().trailing_zeros() as usize;
    let s = build_structure(D, D);
    let m_in = D;
    let r = vec![k(13); 6];

    let k_dec = params.k_rho() as usize;
    let Z_parent = make_z(1000, s.m());
    let Z_split = split_b_matrix_k(&Z_parent, k_dec, params.b()).expect("parent must have a canonical split");
    let mut parent = build_me_from_z(&params, &s, &Z_parent, &r, ell_d, m_in, make_commitment(55_000), 88_000);

    let child_commitments: Vec<Commitment> = (0..k_dec)
        .map(|i| make_commitment(56_000 + i as u64))
        .collect();
    parent.c = combine_commitments_b_pows(&child_commitments, params.b());

    let DecOutcome {
        children,
        ok_y,
        ok_x: ok_X,
        ok_c,
    } = dec_children_with_commit(
        FoldingMode::Optimized,
        &s,
        &params,
        &parent,
        &Z_split,
        ell_d,
        &child_commitments,
        combine_commitments_b_pows,
    );
    assert!(ok_y && ok_X && ok_c, "optimized DEC must satisfy y/X/c checks");
    assert!(verify_dec_public(&s, &params, &parent, &children, combine_commitments_b_pows, ell_d).is_ok());

    let mut tampered_child = children.clone();
    tampered_child[2].eval_a[0][0] += K::ONE;
    assert!(verify_dec_public(&s, &params, &parent, &tampered_child, combine_commitments_b_pows, ell_d).is_err());
}

#[test]
fn dec_children_trusted_split_digits_matches_checked_path() {
    let params = NeoParams::nightstream_p64_k14();
    let ell_d = D.next_power_of_two().trailing_zeros() as usize;
    let s = build_structure(D, D);
    let m_in = D;
    let r = vec![k(17); 6];
    let k_dec = params.k_rho() as usize;

    let cols = s.m() / D;
    let mut z_parent = Mat::zero(D, cols, F::ZERO);
    for rho in 0..D {
        for blk in 0..cols {
            let logical_col = blk * D + rho;
            let value = (logical_col % 7) as u64;
            z_parent[(rho, blk)] = F::from_u64(value);
        }
    }

    let split = split_b_matrix_k_with_nonzero_flags(&z_parent, k_dec, params.b()).expect("split small witness");
    let child_commitments: Vec<Commitment> = (0..k_dec)
        .map(|i| make_commitment(72_000 + i as u64))
        .collect();
    let mut parent = build_me_from_z(&params, &s, &z_parent, &r, ell_d, m_in, make_commitment(71_000), 91_000);
    parent.c = combine_commitments_b_pows(&child_commitments, params.b());
    let superneo_cache = build_superneo_eval_cache(&s).expect("SuperNeo-compatible test structure");

    let checked = dec_children_with_commit_superneo_cached_with_digit_flags(
        FoldingMode::Optimized,
        &s,
        &params,
        &parent,
        split.planes(),
        split.nonzero(),
        ell_d,
        &child_commitments,
        combine_commitments_b_pows,
        &superneo_cache,
    );
    let trusted = dec_children_with_commit_superneo_cached_from_trusted_split_digits(
        FoldingMode::Optimized,
        &s,
        &params,
        &parent,
        &split,
        ell_d,
        &child_commitments,
        combine_commitments_b_pows,
        Some(&superneo_cache),
        None,
    );

    assert_eq!(trusted.ok_y, checked.ok_y, "ok_y mismatch");
    assert_eq!(trusted.ok_x, checked.ok_x, "ok_X mismatch");
    assert_eq!(trusted.ok_c, checked.ok_c, "ok_c mismatch");
    assert_eq!(
        trusted.children, checked.children,
        "trusted split DEC children diverged"
    );
    assert!(
        trusted.ok_y && trusted.ok_x && trusted.ok_c,
        "trusted split DEC must verify"
    );
    let openings = checked
        .children
        .iter()
        .map(|child| neo_ccs::V1_2Evaluations {
            eval_k: child.eval_k[..D].to_vec(),
            eval_a: child
                .eval_a
                .iter()
                .map(|matrix| matrix[..D].to_vec())
                .collect(),
        })
        .collect::<Vec<_>>();
    let uncached = dec_children_with_commit_superneo_cached_from_trusted_split_digits(
        FoldingMode::Optimized,
        &s,
        &params,
        &parent,
        &split,
        ell_d,
        &child_commitments,
        combine_commitments_b_pows,
        None,
        Some(&openings),
    );
    assert_eq!(
        uncached, checked,
        "prepared openings preserve every child and check without a matrix cache"
    );
}

#[cfg(feature = "paper-exact")]
#[test]
fn dec_children_with_commit_optimized_matches_paper_exact() {
    let params = NeoParams::nightstream_p64_k14();
    let ell_d = D.next_power_of_two().trailing_zeros() as usize;
    let s = build_structure(D, D);
    let m_in = D;
    let r = vec![k(19); 6];

    let k_dec = params.k_rho() as usize;
    let Z_parent = make_z(1300, s.m());
    let Z_split = split_b_matrix_k(&Z_parent, k_dec, params.b()).expect("parent must have a canonical split");

    let mut parent = build_me_from_z(&params, &s, &Z_parent, &r, ell_d, m_in, make_commitment(66_000), 99_000);

    let child_commitments: Vec<Commitment> = (0..k_dec)
        .map(|i| make_commitment(67_000 + i as u64))
        .collect();
    parent.c = combine_commitments_b_pows(&child_commitments, params.b());

    let out_opt = dec_children_with_commit(
        FoldingMode::Optimized,
        &s,
        &params,
        &parent,
        &Z_split,
        ell_d,
        &child_commitments,
        combine_commitments_b_pows,
    );
    let out_paper = dec_children_with_commit(
        FoldingMode::PaperExact,
        &s,
        &params,
        &parent,
        &Z_split,
        ell_d,
        &child_commitments,
        combine_commitments_b_pows,
    );

    assert_eq!(out_opt.ok_y, out_paper.ok_y, "ok_y mismatch");
    assert_eq!(out_opt.ok_x, out_paper.ok_x, "ok_X mismatch");
    assert_eq!(out_opt.ok_c, out_paper.ok_c, "ok_c mismatch");
    assert_eq!(
        out_opt.children, out_paper.children,
        "DEC children mismatch between engines"
    );
    assert!(
        out_opt.ok_y && out_opt.ok_x && out_opt.ok_c,
        "canonical DEC split must verify"
    );
}

#[test]
fn rlc_with_commit_k61_boundary_smoke() {
    let params = NeoParams::nightstream_p64_k14();
    let ell_d = D.next_power_of_two().trailing_zeros() as usize;
    let s = build_structure(D, D);
    let m_in = D;
    let r = vec![k(29); 6];

    let k_inputs = 61usize;
    let mut Zs = Vec::with_capacity(k_inputs);
    let mut me_inputs = Vec::with_capacity(k_inputs);

    for i in 0..k_inputs {
        let Z = make_z(1000 + i as u64 * 19, s.m());
        let c = make_commitment(30_000 + i as u64);
        me_inputs.push(build_me_from_z(
            &params,
            &s,
            &Z,
            &r,
            ell_d,
            m_in,
            c,
            40_000 + i as u64 * 2,
        ));
        Zs.push(Z);
    }
    let (rhos_typed, _) = sampled_rhos(&params, k_inputs, false);

    let (parent, _Z_mix) = rlc_with_commit(
        FoldingMode::Optimized,
        &s,
        &params,
        &rhos_typed,
        &me_inputs,
        &Zs,
        ell_d,
        mix_commitments_from_rhos,
    )
    .expect("k=61 rlc_with_commit");

    let parent_public =
        rlc_public(&s, &params, &rhos_typed, &me_inputs, mix_commitments_from_rhos, ell_d).expect("k=61 rlc_public");
    assert_eq!(parent, parent_public, "k=61: public recompute mismatch");
    assert_eq!(parent.eval_a.len(), s.t());
    assert_eq!(parent.eval_k.len(), D.next_power_of_two());
}
