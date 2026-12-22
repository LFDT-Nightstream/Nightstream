//! # The argument's verifier (`Implementation/IVC/Verifier/Final.lean`'s `CompressSetup.game`: each run's fresh
//! sum-check, `FreshCheck` and `ClaimCheck` of each claim, then the model's `Accepts`)
//!
//! Ported from SuperNeo at commit `b4e170d`, `crates/ns-compress/src/verifier.rs` (Apache-2.0;
//! see `NOTICE`), with its fresh claim's Π_CCS as `2e4818e` verifies it
//! (`crates/nightstream/src/lifecycle/bounded_depth/compression.rs`). The argument's checks are
//! SuperNeo's, in the order of Lean's `Accepts`. What differs: the proof's shape and its
//! commitments' lengths are checked before the transcript, the transcript is ours, and the verifier
//! replays it to its draws ([`draws`]) before it checks anything at them, so a replay in another
//! order meets the same checks. Then each run's fresh sum-check and its fresh claim's final value
//! (`claim::fresh_value`), each running claim against its `U_n` (`claim::check`), and the argument
//! ([`checks`]). [`Phases`] times it.

use alloc::vec::Vec;

use pgl_arith::{E, Fq};

use super::akita::Polynomial;
use super::akita::verifier::Opening;
use super::claim;
use super::key::{self, SEED, VerificationKey};
use super::layout::{LOOKUPS, Layout};
use super::sumcheck;
use super::transcript::{self, Counts, Statement};
use super::weights::{self, Challenges, Uses};
use super::{Claim, CompressError, FreshMainRounds, Phases, Proof, Run, claimed_sum, claims, inverse_point, layout_for};

/// Every challenge of a proof's transcript, as the verifier drew them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Draws {
    /// Each fresh sum-check's `α`, `γ` and round challenges.
    pub(crate) fresh: Vec<(Vec<E>, E, Vec<E>)>,
    pub(crate) challenges: Challenges,
    pub(crate) rho: Vec<E>,
    pub(crate) column: Vec<E>,
    pub(crate) zeta: Vec<E>,
    pub(crate) session: Vec<u8>,
}

/// The argument's verifier under any pinned key: `verify` of the crate's API with the key's size
/// and the runs' left to the caller.
pub(crate) fn verify(key: &VerificationKey, runs: &[Run<'_>], proof: &Proof) -> Result<(), CompressError> {
    if let Some(fresh_proof) = &proof.fresh_only {
        return verify_fresh_only(key, runs, fresh_proof);
    }
    if runs.iter().any(|run| run.commitment().len() != run.setup().verifier_key().shape().kappa()) {
        return Err(CompressError::Statement("a run's fresh commitment does not fit its shape"));
    }
    let mut phases = Phases::start("verifier");
    let layout = layout_for(runs, key)?;
    if runs.iter().any(|run| *run.seed() != SEED) {
        return Err(CompressError::Statement("a run's key is not of the pinned key's seed"));
    }
    if proof.rounds.len() != layout.witness_vars || proof.key_rounds.len() != key::LANE_VARS + layout.key_block_vars() {
        return Err(CompressError::Rejected("a sum-check has another number of rounds"));
    }
    if proof.fresh.len() != runs.len()
        || runs.iter().zip(&proof.fresh).any(|(run, rounds)| rounds.len() != run.fresh_counts().rounds || rounds.iter().any(|round| round.len() != run.fresh_counts().coefficients))
    {
        return Err(CompressError::Rejected("a fresh sum-check does not have its run's shape"));
    }
    if proof.named.len() != layout.cells.len() {
        return Err(CompressError::Rejected("the named values do not have the claims' shape"));
    }
    let commitments = commitments(key, &layout)?;
    phases.end("Akita's row");
    let counts = super::counts(runs, &layout, commitments);
    if [proof.witness_commitment.len(), proof.inverse_commitment.len()] != counts.commitments {
        return Err(CompressError::Rejected("a commitment does not have its profile's length"));
    }
    let run_words: Vec<Vec<Fq>> = runs.iter().map(claim::run_words).collect();
    let key_bytes = key.to_bytes();
    let draws = draws(&Statement { key: &key_bytes, runs: &run_words }, counts, proof)?;
    phases.end("the transcript");
    let rho: Vec<Vec<E>> = draws.fresh.iter().map(|(_, _, rho)| rho.clone()).collect();
    let claims = claims(runs, &rho);
    if claims.iter().zip(&proof.named).any(|(claim, named)| named.eval_a.len() != claim.matrices()) {
        return Err(CompressError::Rejected("the named values do not have the claims' shape"));
    }
    let running = runs.iter().filter(|run| run.running().is_some()).count();
    let fresh_check = |i: usize| -> Result<(), CompressError> {
        let run = &runs[i];
        let (alpha, gamma, rho) = &draws.fresh[i];
        let named = &proof.named[running + i];
        let value = sumcheck::check(&proof.fresh[i], rho, E::ZERO)?;
        if value != claim::fresh_value(run.setup(), run.state(), alpha, *gamma, rho, named) {
            return Err(CompressError::Rejected("a run's fresh sum-check ends in another value"));
        }
        Ok(())
    };
    if runs.len() > 1 {
        use rayon::prelude::*;
        if let Some(error) = (0..runs.len()).into_par_iter().find_map_first(|i| fresh_check(i).err()) {
            return Err(error);
        }
    } else {
        for i in 0..runs.len() {
            fresh_check(i)?;
        }
    }
    let ran = runs.iter().filter_map(|run| run.running().map(|u| (run, u)));
    if !ran.zip(&proof.named).all(|((run, u), named)| claim::check(run.setup(), u, run.scale(u), named)) {
        return Err(CompressError::Rejected("a run's named values fail its accumulator's check"));
    }
    phases.end("the fresh sum-checks and the named values checked");
    checks(key, &claims, &layout, proof, &draws)
}

/// The lengths of `W`'s and `V`'s commitments on `layout`'s Akita row under `key`.
pub(crate) fn commitments(key: &VerificationKey, layout: &Layout) -> Result<[usize; 2], CompressError> {
    let akita = key.akita(layout.shape())?;
    Ok([akita.commitment_len(Polynomial::Witness)?, akita.commitment_len(Polynomial::Inverse)?])
}

/// The proof's transcript replayed: each challenge, in the schedule's order.
pub(crate) fn draws(statement: &Statement<'_>, counts: Counts, proof: &Proof) -> Result<Draws, CompressError> {
    let mut sponge = transcript::sponge(statement, &counts);
    let fresh_counts = counts.fresh.clone();
    let mut phase = transcript::start(&mut sponge, statement, counts).witness(&proof.witness_commitment);
    let fresh = fresh_counts
        .iter()
        .zip(&proof.fresh)
        .map(|(each, rounds)| {
            let (alpha, gamma) = phase.start(each.rounds);
            let rho = rounds.iter().map(|round| phase.round(round)).collect();
            (alpha, gamma, rho)
        })
        .collect();
    let named: Vec<Vec<Fq>> = proof.named.iter().map(claim::named_words).collect();
    let (_, phase) = phase.named(&named);
    let (challenges, mut main) = phase.inverse(&proof.inverse_commitment);
    let rho = proof.rounds.iter().map(|round| transcript::Rounds::round(&mut main, round)).collect();
    let (column, mut key_phase) = main.values(proof.witness_value, &proof.inverse_values, proof.key_part);
    let zeta = proof.key_rounds.iter().map(|round| transcript::Rounds::round(&mut key_phase, round)).collect();
    let session = key_phase.value(proof.key_value);
    transcript::finish(sponge)?;
    Ok(Draws { fresh, challenges, rho, column: column.to_vec(), zeta, session })
}

/// Lean's `Accepts` at these draws: the two sum-checks, the key's weight, `G(ρ)` and the lookup's
/// tables at `ρ`, then the Akita opening of the key, `W` and `V`.
pub(crate) fn checks(key: &VerificationKey, claims: &[Claim<'_>], layout: &Layout, proof: &Proof, draws: &Draws) -> Result<(), CompressError> {
    let mut phases = Phases::start("verifier");
    let Draws { challenges, rho, column, zeta, session, .. } = draws;
    let (row_point, scale) = key::row_point_for(challenges.omega, layout.row_vars)?;
    let value = sumcheck::check(&proof.rounds, rho, claimed_sum(claims, &proof.named, challenges))?;
    let key_claim = sumcheck::check(&proof.key_rounds, zeta, proof.key_part)?;
    let uses = Uses::new(layout, challenges, rho);
    if key_claim != scale * proof.key_value * key::weight_at(&uses, zeta) {
        return Err(CompressError::Rejected("the key sum-check ends in another value"));
    }
    let mut key_point = zeta.clone();
    key_point.extend(row_point);

    let low = rho[layout.table_witness_vars..].iter().fold(E::ONE, |product, &coordinate| product * (E::ONE - coordinate));
    let combine = |weights: [E; LOOKUPS]| low * weights.iter().zip(&proof.inverse_values).fold(E::ZERO, |sum, (&weight, &value)| sum + weight * value);
    let inverse = combine(challenges.psi);
    let scaled = combine(core::array::from_fn(|k| challenges.psi[k].scale(challenges.taus[k])));
    let (mut check, mut sum) = (E::ZERO, E::ZERO);
    for (claim, slice, _, _) in layout.tables() {
        let selector = slice.selector(rho);
        let equality = challenges.beta[..slice.vars].iter().zip(rho).fold(E::ONE, |product, (&beta, &rho)| product * (beta * rho + (E::ONE - beta) * (E::ONE - rho)));
        check += challenges.xi[claim] * equality * selector;
        sum += challenges.lambda[claim] * selector;
    }
    let closed = weights::closed_part(claims, layout, challenges, &uses, rho)?;
    phases.end("the sum-checks, the lookup and the closed part");
    let inverse_value = weights::equality(column, LOOKUPS).iter().zip(&proof.inverse_values).fold(E::ZERO, |sum, (&weight, &value)| sum + weight * value);
    let inverse_point = inverse_point(layout, rho, column);
    let open = || {
        key.akita(layout.shape())?.verify(
            [
                Opening { commitment: key.commitment(), point: &key_point, value: proof.key_value },
                Opening { commitment: &proof.witness_commitment, point: rho, value: proof.witness_value },
                Opening { commitment: &proof.inverse_commitment, point: &inverse_point, value: inverse_value },
            ],
            &proof.opening,
            session,
        )
    };
    let (matrices, opened) = super::akita::on_large_stacks(|| rayon::join(|| weights::matrix_part(claims, challenges, &uses), open));
    phases.end("the matrices' part and the opening");
    let weights = proof.key_part + matrices + closed;
    if value != proof.witness_value * (weights - check * inverse) + check * scaled + sum * inverse {
        return Err(CompressError::Rejected("the sum-check ends in another value"));
    }
    opened
}

struct FreshDraw {
    alpha: Vec<E>,
    gamma: E,
    beta: E,
    rho: Vec<E>,
    value: E,
}

fn verify_fresh_only(key: &VerificationKey, runs: &[Run<'_>], proof: &super::FreshOnlyProof) -> Result<(), CompressError> {
    let mut phases = Phases::start("verifier");
    if !super::all_fresh(runs) {
        return Err(CompressError::Rejected("fresh-only proof requires one-step runs"));
    }
    let layout = super::layout_fresh(runs, key)?;
    if runs.iter().any(|run| *run.seed() != SEED) {
        return Err(CompressError::Statement("a run's key is not of the pinned key's seed"));
    }
    if proof.rounds.len() != layout.witness_vars {
        return Err(CompressError::Rejected("a sum-check has another number of rounds"));
    }
    let (batches, batch_of) = super::fresh_batches(runs);
    let factored = matches!(proof.rounds, FreshMainRounds::Factored(_));
    let omitted = if factored { 2 } else { 0 };
    if proof.fresh.len() != batches.len()
        || batches
            .iter()
            .zip(&proof.fresh)
            .any(|((counts, _), rounds)| {
                rounds.len() != counts.rounds
                    || rounds.iter().any(|round| counts.coefficients.checked_sub(omitted) != Some(round.len()))
            })
    {
        return Err(CompressError::Rejected("a fresh sum-check does not have its run's shape"));
    }
    if proof.named.len() != runs.len() || runs.iter().zip(&proof.named).any(|(run, values)| values.len() != run.setup().direct_named_len()) {
        return Err(CompressError::Rejected("the named values do not have the claims' shape"));
    }
    let akita = key.akita_fresh(layout.witness_vars)?;
    let commitment_len = akita.fresh_commitment_len()?;
    phases.end("Akita's row");
    if proof.witness_commitment.len() != commitment_len {
        return Err(CompressError::Rejected("a commitment does not have its profile's length"));
    }
    let wire_kind = super::fresh_only_wire_kind(key, proof.rounds.wire_kind());
    let counts = super::fresh_only_counts(runs, &batches, &layout, commitment_len, wire_kind);
    let run_words: Vec<Vec<Fq>> = runs.iter().map(claim::fresh_run_words).collect();
    let key_bytes = key.to_bytes();
    let statement = Statement { key: &key_bytes, runs: &run_words };
    let mut sponge = transcript::fresh_only::sponge(&statement, &counts);
    let mut phase = transcript::fresh_only::start(&mut sponge, &statement, counts).witness(&proof.witness_commitment);
    let mut fresh_draws: Vec<FreshDraw> = Vec::with_capacity(batches.len());
    for ((counts, _), rounds) in batches.iter().zip(&proof.fresh) {
        let (alpha, gamma, beta) = phase.start(counts.rounds);
        let mut rho = Vec::with_capacity(counts.rounds);
        let mut value = E::ZERO;
        for (message, &coordinate) in rounds.iter().zip(&alpha) {
            let expanded;
            let round = if factored {
                expanded = super::factored::unpack(message, coordinate, value);
                &expanded
            } else {
                message
            };
            let challenge = phase.round(round);
            value = sumcheck::check_round(round, challenge, value)?;
            rho.push(challenge);
        }
        fresh_draws.push(FreshDraw { alpha, gamma, beta, rho, value });
    }
    let named_words: Vec<Vec<Fq>> = proof.named.iter().map(|values| claim::scalar_named_words(values)).collect();
    let (omega, mu, mut main) = phase.named(&named_words);
    let mut value = weights::fresh_only_claimed_sum(&proof.named, omega, mu);
    let mut rho_main = Vec::with_capacity(layout.witness_vars);
    for index in 0..layout.witness_vars {
        let coefficients = match &proof.rounds {
            FreshMainRounds::Full(rounds) => rounds[index],
            FreshMainRounds::Factored(rounds) => {
                let [constant, quadratic] = rounds[index];
                [constant, value - (constant + constant) - quadratic, quadratic]
            }
        };
        let challenge = transcript::Rounds::round(&mut main, &coefficients);
        value = sumcheck::check_round(&coefficients, challenge, value)?;
        rho_main.push(challenge);
    }
    let session = main.value(proof.witness_value);
    transcript::finish(sponge)?;
    phases.end("the transcript and the sum-checks' rounds");

    let fresh_checks = || {
        for ((_, members), draw) in batches.iter().zip(&fresh_draws) {
            let batch_runs: Vec<&Run<'_>> = members.iter().map(|&idx| &runs[idx]).collect();
            let batch_named: Vec<&[E]> = members.iter().map(|&idx| proof.named[idx].as_slice()).collect();
            if draw.value != claim::batched_fresh_value(&batch_runs, &draw.alpha, draw.gamma, draw.beta, &draw.rho, &batch_named) {
                return Err(CompressError::Rejected("a run's fresh sum-check ends in another value"));
            }
        }
        Ok(())
    };
    let rho_fresh: Vec<Vec<E>> = fresh_draws.iter().map(|draw| draw.rho.clone()).collect();
    let g_at_rho = || weights::fresh_only_g_at_rho(runs, &batch_of, &rho_fresh, &layout, omega, mu, &rho_main);
    let open = || akita.verify_fresh(Opening { commitment: &proof.witness_commitment, point: &rho_main, value: proof.witness_value }, &proof.opening, &session);
    let (fresh_checked, (g_at_rho, opened)) = super::akita::on_large_stacks(|| rayon::join(fresh_checks, || rayon::join(g_at_rho, open)));
    phases.end("the fresh values, the matrices' part and the opening");
    fresh_checked?;
    if value != proof.witness_value * g_at_rho {
        return Err(CompressError::Rejected("the sum-check ends in another value"));
    }
    opened
}
