//! Akita d50f700, `extension_claim.rs::verify_eor_sumcheck_with_stream` and `eor_sites.rs`.
use akita_config::{
    RecursiveCommitmentConfig, TrustedScheduleCatalog, proof_optimized::fp64,
    transcript_instance_descriptor,
};
use akita_params::{
    BasisMode, ChallengeFieldOrder, ChunkedWitnessCfg, GrindingPlan, GrindingSite,
    OpeningClaimsLayout, PolynomialGroupLayout, SetupMode, SumcheckProtocol,
    verifier_setup_matrix_capacity_for_schedule,
};
use akita_sumcheck::{InfallibleSumcheck, SumcheckInstanceProver, SumcheckShape};
use akita_transcript::{
    ProtocolSiteId, ext_challenge, new_prover_channel, new_verifier_channel, public_extensions,
};
use akita_types::{
    AkitaSetupDescriptor, FoldSite, GrindingReplay, GrindingSumcheckProver,
    GrindingSumcheckVerifier, ProverGrinding, VerifierGrinding,
    derive_tensor_extension_opening_claim_from_partials, eor_final_claims, eor_prefix,
    ring_subfield_packed_extension_opening_point, sample_akita_setup_seed,
    tensor_equality_factor_eval_at_point, tensor_reduction_claim_from_rows,
    tensor_row_partials_from_columns,
};
use jolt_field::{CanonicalBytes, ExtField, One, Ring, Zero};
use jolt_poly::UnivariatePoly;

type F = fp64::Field;
type E = fp64::ExtensionField;
const SESSION: &[u8] = b"pgl-key30-30-level2-eor-synthetic";

fn element(a: u64, b: u64) -> E {
    E::new(F::from_u64(a), F::from_u64(b))
}
fn packed_word() -> E {
    element(734, 109)
}

struct TensorProduct {
    tail: Vec<E>,
    eta: E,
    prefix: Vec<E>,
    input: E,
}

impl TensorProduct {
    fn weight(&self, point: &[E]) -> E {
        tensor_equality_factor_eval_at_point::<F, E>(&self.tail[..point.len()], &[self.eta], point)
            .unwrap()
    }
    fn witness(first: E) -> E {
        packed_word() * (E::one() + first)
    }
}

impl SumcheckInstanceProver<E> for TensorProduct {
    fn num_rounds(&self) -> usize {
        self.tail.len()
    }
    fn degree_bound(&self) -> usize {
        2
    }
    fn input_claim(&self) -> E {
        self.input
    }
    fn compute_round_univariate(&mut self, round: usize, claimed: E) -> UnivariatePoly<E> {
        let mut point = self.prefix.clone();
        point.push(E::zero());
        let w0 = self.weight(&point);
        let c0 = w0 * Self::witness(point[0]);
        point[round] = E::one();
        let w1 = self.weight(&point);
        let one = w1 * Self::witness(point[0]);
        assert_eq!(c0 + one, claimed);
        let c2 = if round == 0 {
            (w1 - w0) * packed_word()
        } else {
            E::zero()
        };
        UnivariatePoly::new(vec![c0, one - c0 - c2, c2])
    }
    fn ingest_challenge(&mut self, _: usize, challenge: E) {
        self.prefix.push(challenge);
    }
}

fn main() {
    let dir = pgl_testvec::vectors_dir();
    let artifact = dir.join("../crates/protogalattice/artifacts/key30_v30.aks");
    let catalog =
        TrustedScheduleCatalog::<RecursiveCommitmentConfig<fp64::Dense>>::from_artifact_bytes(
            &std::fs::read(artifact).unwrap(),
            ChunkedWitnessCfg::default_non_chunked(),
        )
        .unwrap();
    let row = catalog
        .rows()
        .find(|row| row.profiles().precommitteds[1].group.num_vars() == 30)
        .unwrap();
    let schedule = row.schedule();
    let params = &schedule.recursive_folds[1].params;
    let arity = params.recursive_opening_num_vars().unwrap();
    assert_eq!((arity, params.d_a()), (24, 128));
    assert!(matches!(
        params.opening_method(),
        akita_params::OpeningMethod::EvaluationTrace
    ));
    let batch = row.profiles().opening_layout().unwrap();
    let capacity =
        verifier_setup_matrix_capacity_for_schedule(schedule, &batch, SetupMode::Check).unwrap();
    let setup = AkitaSetupDescriptor {
        max_num_vars: 30,
        max_num_batched_polys: 3,
        num_field_elements: capacity.num_field_elements,
        setup_seed: sample_akita_setup_seed(),
    };
    let (all, _) = transcript_instance_descriptor::<F, RecursiveCommitmentConfig<fp64::Dense>>(
        &setup,
        &batch,
        row.selection(),
        schedule,
        BasisMode::Lagrange,
        None,
    )
    .unwrap();
    let runs = all
        .runs()
        .iter()
        .filter(|run| {
            matches!(
                run.site(),
                GrindingSite::ExtensionOpeningPoint { level: 2 }
                    | GrindingSite::SumcheckRound {
                        protocol: SumcheckProtocol::ExtensionOpeningReduction,
                        level: 2,
                        ..
                    }
            )
        })
        .cloned()
        .collect();
    let plan = GrindingPlan::new(
        runs,
        ChallengeFieldOrder::from_field(64, 2, 18446744073709551557).unwrap(),
    )
    .unwrap();
    assert_eq!(plan.runs().len(), 24);
    let layout =
        OpeningClaimsLayout::from_groups(vec![PolynomialGroupLayout::singleton(arity)]).unwrap();
    let point: Vec<_> = (0..arity as u64)
        .map(|i| element(7 + 2 * i, 3 + 5 * i))
        .collect();
    let scaling = E::one() + point[1];
    let partials = vec![element(734, 0) * scaling, element(109, 0) * scaling];
    let opening =
        derive_tensor_extension_opening_claim_from_partials::<F, E>(&point, &partials).unwrap();
    let shape = SumcheckShape::new(arity - 1, 2).unwrap();
    let site = ProtocolSiteId::default();
    let group = FoldSite::GroupPoint { level: 2, group: 0 }.id().unwrap();
    let mut state = new_prover_channel(SESSION);
    ext_challenge::<E, _>(&mut state, site).unwrap();
    public_extensions::<F, E, _>(&mut state, site, &[opening]).unwrap();
    let mut prover = ProverGrinding::new(&mut state, &plan);
    let prefix =
        eor_prefix::<F, E, _>(&mut prover, &layout, &[opening], partials.clone(), 2).unwrap();
    let rows = tensor_row_partials_from_columns::<F, E>(&partials).unwrap();
    let input = tensor_reduction_claim_from_rows::<F, E>(&rows, &prefix.eta).unwrap();
    let mut product = TensorProduct {
        tail: point[1..].to_vec(),
        eta: prefix.eta[0],
        prefix: vec![],
        input,
    };
    let mut rounds = GrindingSumcheckProver::<F, E>::new(
        &mut prover,
        SumcheckProtocol::ExtensionOpeningReduction,
        2,
        0,
    );
    let (rho, output) = akita_sumcheck::prove_sumcheck::<F, E, _, _>(
        &mut InfallibleSumcheck(&mut product),
        &mut rounds,
        shape,
        0,
    )
    .unwrap();
    let weight = product.weight(&rho);
    assert_eq!(output, weight * TensorProduct::witness(rho[0]));
    eor_final_claims::<F, E, _>(&mut prover, &layout, &mut [output], 2).unwrap();
    let packed =
        ring_subfield_packed_extension_opening_point::<F, E, 128>(rho.len(), &rho).unwrap();
    public_extensions::<F, E, _>(prover.state_mut(), group, &packed).unwrap();
    let next = ext_challenge::<E, _>(prover.state_mut(), site).unwrap();
    prover.finish().unwrap();
    let proof = state.narg_string();
    let mut state = new_verifier_channel(SESSION, proof);
    ext_challenge::<E, _>(&mut state, site).unwrap();
    public_extensions::<F, E, _>(&mut state, site, &[opening]).unwrap();
    let mut verifier = VerifierGrinding::new(&mut state, &plan);
    let replay =
        eor_prefix::<F, E, _>(&mut verifier, &layout, &[opening], vec![E::zero(); 2], 2).unwrap();
    assert_eq!(replay, prefix);
    let mut rounds = GrindingSumcheckVerifier::<F, E>::new(
        &mut verifier,
        SumcheckProtocol::ExtensionOpeningReduction,
        2,
        0,
    );
    let result =
        akita_sumcheck::verify_sumcheck_rounds::<F, E, _>(&mut rounds, 0, input, shape).unwrap();
    assert_eq!(result.challenges, rho);
    let mut final_claim = [E::zero()];
    eor_final_claims::<F, E, _>(&mut verifier, &layout, &mut final_claim, 2).unwrap();
    assert_eq!(final_claim, [result.output_claim]);
    public_extensions::<F, E, _>(verifier.state_mut(), group, &packed).unwrap();
    assert_eq!(
        ext_challenge::<E, _>(verifier.state_mut(), site).unwrap(),
        next
    );
    verifier.finish().unwrap().check_eof(state).unwrap();
    let mut bytes = (proof.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(proof);
    for value in [opening, prefix.eta[0], input, output, weight]
        .into_iter()
        .chain(rho)
        .chain(packed)
        .chain([next])
    {
        for word in value.to_base_vec() {
            bytes.extend(word.to_bytes_le_vec());
        }
    }
    let path = dir.join("compressed/akita_extension_segment.bin");
    if std::env::args().nth(1).as_deref() == Some("--check") {
        let committed = std::fs::read(&path).unwrap();
        assert_eq!(bytes, committed, "akita_extension_segment.bin differs from generated bytes");
    } else {
        std::fs::write(&path, bytes).unwrap();
    }
}
