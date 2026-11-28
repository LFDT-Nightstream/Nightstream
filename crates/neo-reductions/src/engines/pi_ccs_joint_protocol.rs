use neo_ajtai::Commitment as Cmt;
use neo_ccs::{CcsClaim, CcsStructure, CeClaim};
use neo_math::{KExtensions, D, F, K};
use neo_params::NeoParams;
use neo_transcript::{fold_domain_chunk_v1_2, Poseidon2Transcript};
use p3_field::PrimeCharacteristicRing;

use crate::engines::pi_ccs_joint::{
    build_joint_dims, JointDims, ProtocolTrace, TraceEvent, ALPHA_TAG, GAMMA_TAG, ROUND_CHALLENGE_TAG,
};
use crate::engines::pi_ccs_protocol::{Challenges, PiCcsProof};
use crate::error::PiCcsError;

const RATE: usize = neo_ccs::crypto::poseidon2::RATE;

/// The bounded-depth scheme's light fold checks the fresh source only, and its refresh fold
/// binds the PiDEC children after the statement (Lean `BoundedDepth.Keys`).
#[derive(Clone, Copy, Debug)]
pub struct FoldProfile<'a> {
    pub domain: [F; RATE],
    pub children: &'a [F],
    pub norm: NormSources,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormSources {
    All,
    Fresh,
}

impl NormSources {
    pub fn count(self, fresh: usize, running: usize) -> usize {
        match self {
            Self::All => fresh + running,
            Self::Fresh => fresh,
        }
    }
}

impl FoldProfile<'static> {
    pub fn production() -> Self {
        Self {
            domain: fold_domain_chunk_v1_2(),
            children: &[],
            norm: NormSources::All,
        }
    }
}

pub type V1_2OutputOpening = neo_ccs::V1_2Evaluations<K>;

pub trait PaperJointRoundOracle {
    fn evals_at(&mut self, points: &[K]) -> Result<Vec<K>, PiCcsError>;
    fn num_rounds(&self) -> usize;
    fn degree_bound(&self) -> usize;
    fn fold(&mut self, challenge: K) -> Result<(), PiCcsError>;

    fn output_openings(&mut self, _point: &[K]) -> Result<Option<Vec<V1_2OutputOpening>>, PiCcsError> {
        Ok(None)
    }
}

fn k_fields(output: &mut Vec<F>, value: K) {
    output.extend_from_slice(&value.as_coeffs());
}

fn append(transcript: &mut Poseidon2Transcript, trace: &mut ProtocolTrace, fields: Vec<F>) {
    transcript.absorb_v1_2(&fields);
    trace.events.push(TraceEvent::Absorb(fields));
}

fn read_coin(transcript: &mut Poseidon2Transcript, trace: &mut ProtocolTrace, label: u64, index: Option<usize>) -> K {
    let coin = transcript.read_coin_v1_2();
    let value = K::new(coin.value);
    trace
        .events
        .push(TraceEvent::Challenge { label, index, value });
    if coin.absorbed_zero_chunk {
        trace.events.push(TraceEvent::Absorb(vec![F::new(0); RATE]));
    }
    value
}

fn check_commitment(commitment: &Cmt, params: &NeoParams) -> Result<(), PiCcsError> {
    if commitment.d() != D
        || commitment.kappa() != params.kappa() as usize
        || commitment.data().len() != D * params.kappa() as usize
    {
        return Err(PiCcsError::InvalidInput(
            "PiCCS v1_2 commitment does not have the fixed Ajtai shape".into(),
        ));
    }
    Ok(())
}

fn validate_selected_inputs(
    structure: &CcsStructure<F>,
    fresh: &[CcsClaim<Cmt, F>],
    running: &[CeClaim<Cmt, F, K>],
    dims: JointDims,
) -> Result<(), PiCcsError> {
    for (index, claim) in fresh.iter().enumerate() {
        if claim.m_in > structure.m() || claim.x.len() != claim.m_in || claim.m_in % D != 0 {
            return Err(PiCcsError::InvalidInput(format!(
                "optimized fresh claim {index} is not a complete whole-ring public input"
            )));
        }
    }
    for (index, claim) in running.iter().enumerate() {
        if claim.m_in > structure.m()
            || claim.X.rows() != D
            || neo_ccs::superneo_public_x_cols(claim.m_in) != Some(claim.X.cols())
            || claim.eval_k.len() != D.next_power_of_two()
            || claim.eval_a.len() != dims.matrix_count
        {
            return Err(PiCcsError::InvalidInput(format!(
                "optimized running claim {index} does not have the selected paper shape"
            )));
        }
        if claim.eval_k.iter().skip(D).any(|&value| value != K::ZERO) {
            return Err(PiCcsError::InvalidInput(format!(
                "optimized running claim {index} Eval_K is not canonical"
            )));
        }
        for (matrix, coefficients) in claim.eval_a.iter().enumerate() {
            if coefficients.len() != D.next_power_of_two() || coefficients.iter().skip(D).any(|&value| value != K::ZERO)
            {
                return Err(PiCcsError::InvalidInput(format!(
                    "optimized running claim {index} Eval_A matrix {matrix} is not canonical"
                )));
            }
        }
    }
    Ok(())
}

fn statement_dims(
    params: &NeoParams,
    structure: &CcsStructure<F>,
    fresh: &[CcsClaim<Cmt, F>],
    running: &[CeClaim<Cmt, F, K>],
) -> Result<JointDims, PiCcsError> {
    let dims = build_joint_dims(params, structure, fresh.len(), running.len())?;
    validate_selected_inputs(structure, fresh, running, dims)?;
    for claim in running {
        check_commitment(&claim.c, params)?;
    }
    if fresh.iter().any(|claim| claim.adv.is_some()) || running.iter().any(|claim| claim.adv.is_some()) {
        return Err(PiCcsError::InvalidInput(
            "PiCCS v1_2 does not bind auxiliary lane commitments".into(),
        ));
    }
    if fresh.is_empty() {
        return Err(PiCcsError::InvalidInput(
            "PiCCS v1_2 digest-only statement requires a fresh claim".into(),
        ));
    }
    let prior_point = running
        .first()
        .map_or_else(|| vec![K::ZERO; dims.variables], |claim| claim.r.clone());
    if prior_point.len() != dims.variables || running.iter().any(|claim| claim.r != prior_point) {
        return Err(PiCcsError::InvalidInput(
            "PiCCS v1_2 running claims must share the complete prior point".into(),
        ));
    }
    Ok(dims)
}

fn statement_fields(params: &NeoParams, fresh: &[CcsClaim<Cmt, F>], children: &[F]) -> Result<Vec<F>, PiCcsError> {
    let mut statement = neo_transcript::prior_digest_v1_2(&fresh[0].x).to_vec();
    let mut index = 0;
    while index < fresh.len() {
        let claim = &fresh[index];
        check_commitment(&claim.c, params)?;
        statement.extend_from_slice(claim.c.data());
        statement.extend_from_slice(&claim.x);
        index += 1;
    }
    statement.extend_from_slice(children);
    Ok(statement)
}

fn sample_alpha(transcript: &mut Poseidon2Transcript, trace: &mut ProtocolTrace, variables: usize) -> Vec<K> {
    let mut alpha = Vec::with_capacity(variables);
    while alpha.len() < variables {
        let index = alpha.len();
        alpha.push(read_coin(transcript, trace, ALPHA_TAG, Some(index)));
    }
    alpha
}

pub(crate) fn bind_and_sample_with_trace(
    transcript: &mut Poseidon2Transcript,
    trace: &mut ProtocolTrace,
    params: &NeoParams,
    structure: &CcsStructure<F>,
    fresh: &[CcsClaim<Cmt, F>],
    running: &[CeClaim<Cmt, F, K>],
    profile: &FoldProfile<'_>,
) -> Result<(JointDims, Challenges), PiCcsError> {
    let dims = statement_dims(params, structure, fresh, running)?;
    transcript.reset_v1_2();
    append(transcript, trace, profile.domain.to_vec());

    let statement = statement_fields(params, fresh, profile.children)?;
    append(transcript, trace, statement);

    let alpha = sample_alpha(transcript, trace, dims.variables);
    let gamma = read_coin(transcript, trace, GAMMA_TAG, None);
    trace.alpha = alpha.clone();
    trace.gamma = gamma;
    trace.pre_sumcheck_state = transcript.state();
    Ok((dims, Challenges::new(alpha, gamma)))
}

pub fn prove_phase<O: PaperJointRoundOracle + ?Sized>(
    transcript: &mut Poseidon2Transcript,
    trace: &mut ProtocolTrace,
    initial_claim: K,
    oracle: &mut O,
) -> Result<(Vec<Vec<K>>, Vec<K>, K), PiCcsError> {
    trace.initial_claim = initial_claim;
    let mut claim = initial_claim;
    let mut rounds = Vec::with_capacity(oracle.num_rounds());
    let mut challenges = Vec::with_capacity(oracle.num_rounds());
    for round in 0..oracle.num_rounds() {
        let points: Vec<K> = (0..=oracle.degree_bound())
            .map(|value| K::from(F::from_u64(value as u64)))
            .collect();
        let evaluations = oracle.evals_at(&points)?;
        if evaluations.len() != points.len() || evaluations[0] + evaluations[1] != claim {
            let actual =
                evaluations.first().copied().unwrap_or(K::ZERO) + evaluations.get(1).copied().unwrap_or(K::ZERO);
            return Err(PiCcsError::SumcheckError(format!(
                "optimized joint SumCheck invariant failed at round {round}: expected {claim:?}, got {actual:?}"
            )));
        }
        let coefficients = crate::sumcheck::interpolate_from_evals(&points, &evaluations);
        let mut fields = Vec::with_capacity(coefficients.len() * 2);
        for &coefficient in &coefficients {
            k_fields(&mut fields, coefficient);
        }
        append(transcript, trace, fields);
        let challenge = read_coin(transcript, trace, ROUND_CHALLENGE_TAG, Some(round));
        claim = crate::sumcheck::poly_eval_k(&coefficients, challenge);
        oracle.fold(challenge)?;
        rounds.push(coefficients);
        challenges.push(challenge);
        trace.round_states.push(transcript.state());
        trace.round_claims.push(claim);
    }
    trace.rounds = rounds.clone();
    trace.round_challenges = challenges.clone();
    trace.terminal_claim = claim;
    Ok((rounds, challenges, claim))
}

fn check_round_shape(dims: JointDims, rounds: &[Vec<K>]) -> Result<(), PiCcsError> {
    if rounds.len() != dims.variables || rounds.iter().any(|round| round.len() != dims.degree + 1) {
        return Err(PiCcsError::InvalidInput(
            "optimized joint SumCheck message shape mismatch".into(),
        ));
    }
    Ok(())
}

fn round_fields(coefficients: &[K]) -> Vec<F> {
    let mut fields = Vec::with_capacity(coefficients.len() * 2);
    let mut index = 0;
    while index < coefficients.len() {
        let [a, b] = neo_math::field::coefficients(coefficients[index]);
        fields.push(a);
        fields.push(b);
        index += 1;
    }
    fields
}

fn check_round(round_index: usize, coefficients: &[K], claim: K) -> Result<(), PiCcsError> {
    if coefficients[0] + crate::sumcheck::poly_eval_k(coefficients, K::ONE) != claim {
        return Err(PiCcsError::SumcheckError(format!(
            "optimized verifier rejected SumCheck round {round_index}"
        )));
    }
    Ok(())
}

fn verify_phase(
    transcript: &mut Poseidon2Transcript,
    trace: &mut ProtocolTrace,
    dims: JointDims,
    initial_claim: K,
    rounds: &[Vec<K>],
) -> Result<(Vec<K>, K), PiCcsError> {
    check_round_shape(dims, rounds)?;
    trace.initial_claim = initial_claim;
    let mut claim = initial_claim;
    let mut challenges = Vec::with_capacity(dims.variables);
    while challenges.len() < rounds.len() {
        let round_index = challenges.len();
        let coefficients = &rounds[round_index];
        check_round(round_index, coefficients, claim)?;
        append(transcript, trace, round_fields(coefficients));
        let challenge = read_coin(transcript, trace, ROUND_CHALLENGE_TAG, Some(round_index));
        claim = crate::sumcheck::poly_eval_k(coefficients, challenge);
        challenges.push(challenge);
        trace.round_states.push(transcript.state());
        trace.round_claims.push(claim);
    }
    trace.rounds = rounds.to_vec();
    trace.round_challenges = challenges.clone();
    trace.terminal_claim = claim;
    Ok((challenges, claim))
}

fn append_family(fields: &mut Vec<F>, family: &[K]) {
    let mut index = 0;
    while index < D {
        let [a, b] = neo_math::field::coefficients(family[index]);
        fields.push(a);
        fields.push(b);
        index += 1;
    }
}

fn append_output(fields: &mut Vec<F>, output: &CeClaim<Cmt, F, K>, matrix_count: usize) -> Result<(), PiCcsError> {
    if output.eval_k.len() < D || output.eval_a.len() != matrix_count {
        return Err(PiCcsError::InvalidInput(
            "optimized output v1_2 families are incomplete".into(),
        ));
    }
    append_family(fields, &output.eval_k);
    let mut matrix = 0;
    while matrix < matrix_count {
        let family = &output.eval_a[matrix];
        if family.len() < D {
            return Err(PiCcsError::InvalidInput("optimized ring output is incomplete".into()));
        }
        append_family(fields, family);
        matrix += 1;
    }
    Ok(())
}

/// The SuperNeo v1.2 Section 7.3 output message.
pub fn output_message_fields(outputs: &[CeClaim<Cmt, F, K>], dims: JointDims) -> Result<Vec<F>, PiCcsError> {
    let mut fields = Vec::with_capacity(outputs.len() * (dims.matrix_count + 1) * D * 2);
    let mut index = 0;
    while index < outputs.len() {
        append_output(&mut fields, &outputs[index], dims.matrix_count)?;
        index += 1;
    }
    Ok(fields)
}

pub fn absorb_outputs(
    transcript: &mut Poseidon2Transcript,
    trace: &mut ProtocolTrace,
    outputs: &[CeClaim<Cmt, F, K>],
    dims: JointDims,
) -> Result<[u8; 32], PiCcsError> {
    let fields = output_message_fields(outputs, dims)?;
    append(transcript, trace, fields);
    trace.outgoing_state = transcript.state();
    let digest = transcript.state_prefix_v1_2();
    trace.final_digest = digest;
    Ok(digest)
}

pub fn assemble_proof(rounds: Vec<Vec<K>>) -> PiCcsProof {
    let mut proof = PiCcsProof::new(rounds);
    proof.canonicalize();
    proof
}

fn validate_outputs(
    structure: &CcsStructure<F>,
    fresh: &[CcsClaim<Cmt, F>],
    running: &[CeClaim<Cmt, F, K>],
    outputs: &[CeClaim<Cmt, F, K>],
    point: &[K],
    dims: JointDims,
) -> Result<(), PiCcsError> {
    if outputs.len() != fresh.len() + running.len() {
        return Err(PiCcsError::InvalidInput(
            "optimized output source count mismatch".into(),
        ));
    }
    for output in outputs {
        if output.r != point
            || output.X.rows() != D
            || neo_ccs::superneo_public_x_cols(output.m_in) != Some(output.X.cols())
            || output.eval_k.len() != D.next_power_of_two()
            || output.eval_a.len() != dims.matrix_count
        {
            return Err(PiCcsError::InvalidInput(
                "optimized output does not have the one-joint shape".into(),
            ));
        }
        if output.eval_k.iter().skip(D).any(|&value| value != K::ZERO) {
            return Err(PiCcsError::InvalidInput(
                "optimized Eval_K output is not canonical".into(),
            ));
        }
        for row in &output.eval_a {
            if row.len() != D.next_power_of_two() || row.iter().skip(D).any(|&value| value != K::ZERO) {
                return Err(PiCcsError::InvalidInput("optimized output is not canonical".into()));
            }
        }
    }
    for (claim, output) in fresh.iter().zip(outputs) {
        if claim.c != output.c || claim.m_in != output.m_in || claim.adv != output.adv {
            return Err(PiCcsError::ProtocolError(
                "fresh output changed its public instance".into(),
            ));
        }
        if claim.m_in % D != 0 || claim.x.len() != claim.m_in {
            return Err(PiCcsError::InvalidInput(
                "fresh public input is not whole-ring aligned".into(),
            ));
        }
        for (coordinate, &value) in claim.x.iter().enumerate() {
            if output.X[(coordinate % D, coordinate / D)] != value {
                return Err(PiCcsError::ProtocolError(
                    "fresh output changed a public input coordinate".into(),
                ));
            }
        }
    }
    for (claim, output) in running.iter().zip(outputs.iter().skip(fresh.len())) {
        if claim.c != output.c || claim.X != output.X || claim.m_in != output.m_in || claim.adv != output.adv {
            return Err(PiCcsError::ProtocolError(
                "carried output changed its public instance".into(),
            ));
        }
    }
    let _ = structure;
    Ok(())
}

fn verifier_initial<'a>(
    structure: &CcsStructure<F>,
    running: &'a [CeClaim<Cmt, F, K>],
    dims: JointDims,
    challenges: &Challenges,
) -> Result<(Option<&'a [K]>, K), PiCcsError> {
    let prior_point = crate::engines::utils::shared_me_input_r(running, dims.variables)?;
    let claim = crate::engines::optimized_engine::paper_joint::initial_claim(structure, challenges, running)?;
    Ok((prior_point, claim))
}

fn verifier_terminal(
    structure: &CcsStructure<F>,
    params: &NeoParams,
    challenges: &Challenges,
    fresh: usize,
    running: usize,
    profile: &FoldProfile<'_>,
    prior_point: Option<&[K]>,
    point: &[K],
    outputs: &[CeClaim<Cmt, F, K>],
) -> Result<crate::engines::pi_ccs_joint::TerminalComponents, PiCcsError> {
    crate::engines::optimized_engine::paper_joint::terminal_components::<F>(
        structure,
        params,
        challenges,
        fresh,
        profile.norm.count(fresh, running),
        prior_point,
        point,
        outputs,
    )
}

pub(crate) fn verify_with_trace(
    transcript: &mut Poseidon2Transcript,
    params: &NeoParams,
    structure: &CcsStructure<F>,
    fresh: &[CcsClaim<Cmt, F>],
    running: &[CeClaim<Cmt, F, K>],
    outputs: &[CeClaim<Cmt, F, K>],
    proof: &PiCcsProof,
    profile: &FoldProfile<'_>,
) -> Result<(bool, ProtocolTrace), PiCcsError> {
    let mut trace = ProtocolTrace::default();
    let (dims, challenges) =
        bind_and_sample_with_trace(transcript, &mut trace, params, structure, fresh, running, profile)?;
    let (prior_point, initial) = verifier_initial(structure, running, dims, &challenges)?;
    let (point, final_claim) = verify_phase(transcript, &mut trace, dims, initial, &proof.sumcheck_rounds)?;
    validate_outputs(structure, fresh, running, outputs, &point, dims)?;
    let terminal = verifier_terminal(
        structure,
        params,
        &challenges,
        fresh.len(),
        running.len(),
        profile,
        prior_point,
        &point,
        outputs,
    )?;
    let expected = terminal.terminal;
    trace.terminal_components = terminal;
    let digest = absorb_outputs(transcript, &mut trace, outputs, dims)?;
    if outputs.iter().any(|output| output.fold_digest != digest) {
        return Err(PiCcsError::ProtocolError(
            "optimized output digest does not match transcript replay".into(),
        ));
    }
    Ok((final_claim == expected, trace))
}
