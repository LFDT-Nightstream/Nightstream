use alloc::vec::Vec;

use super::config::{
    CommitmentConfig, RecursiveCommitmentConfig, ResolvedScheduleRow, TrustedScheduleCatalog, ValidatedScheduleCatalog, policy_of, proof_optimized::fp64,
};
use super::params::{ChunkedWitnessCfg, GroupCommitPhaseParams};
use super::types::{Commitment, CommittedGroup, RingVec};
use super::{CompressError, Polynomial, Schedules, Shape, base, bytes_of, failed};
use pgl_arith::Fq;

pub(crate) type Config = RecursiveCommitmentConfig<fp64::Dense>;

pub(crate) fn catalog_files(files: &[&[u8]]) -> Result<TrustedScheduleCatalog<Config>, CompressError> {
    let chunking = ChunkedWitnessCfg::default_non_chunked();
    let mut rows = Vec::new();
    for bytes in files {
        let file = TrustedScheduleCatalog::<Config>::from_artifact_bytes(bytes, chunking).map_err(failed)?;
        rows.extend(file.rows().map(|row| (row.profiles().clone(), row.schedule().clone())));
    }
    let catalog = ValidatedScheduleCatalog::try_new(Config::schedule_family_name(), rows, &policy_of::<Config>(chunking), Config::ring_challenge_config)
        .map_err(failed)?;
    TrustedScheduleCatalog::new(catalog, chunking).map_err(failed)
}

pub(crate) fn catalog(schedules: &Schedules) -> Result<TrustedScheduleCatalog<Config>, CompressError> {
    let mut files = schedules.files.to_vec();
    files.push(schedules.fresh_file);
    catalog_files(&files)
}

pub(crate) fn row(catalog: &TrustedScheduleCatalog<Config>, shape: Shape) -> Result<&ResolvedScheduleRow, CompressError> {
    let single = |profile: &GroupCommitPhaseParams, vars: usize| profile.group.num_vars() == vars && profile.group.num_polynomials() == 1;
    catalog
        .rows()
        .find(|row| {
            let profiles = row.profiles();
            single(&profiles.final_group, shape.inverse) && matches!(&profiles.precommitteds[..], [key, witness] if single(key, shape.key) && single(witness, shape.witness))
        })
        .ok_or(CompressError::Layout("no Akita schedule row has these polynomials"))
}

pub(crate) fn fresh_row(catalog: &TrustedScheduleCatalog<Config>, witness_vars: usize) -> Result<&ResolvedScheduleRow, CompressError> {
    catalog
        .rows()
        .find(|row| {
            let profiles = row.profiles();
            profiles.precommitteds.is_empty() && profiles.final_group.group.num_vars() == witness_vars && profiles.final_group.group.num_polynomials() == 1
        })
        .ok_or(CompressError::Layout("no Akita schedule row has this witness size"))
}

pub(crate) fn profile(row: &ResolvedScheduleRow, polynomial: Polynomial) -> &GroupCommitPhaseParams {
    let profiles = row.profiles();
    match polynomial {
        Polynomial::Key => &profiles.precommitteds[0],
        Polynomial::Witness => &profiles.precommitteds[1],
        Polynomial::Inverse => &profiles.final_group,
    }
}

pub(crate) fn fresh_profile(row: &ResolvedScheduleRow) -> &GroupCommitPhaseParams {
    &row.profiles().final_group
}

/// The bytes of a commitment to the row's polynomial. The profile fixes a commitment's
/// coefficients, so a commitment of zeros is as long as any, and the transcript's pattern takes its
/// count from the row alone.
pub(crate) fn commitment_len(row: &ResolvedScheduleRow, polynomial: Polynomial) -> Result<usize, CompressError> {
    profile_commitment_len(*profile(row, polynomial))
}

pub(crate) fn fresh_commitment_len(row: &ResolvedScheduleRow) -> Result<usize, CompressError> {
    profile_commitment_len(*fresh_profile(row))
}

fn profile_commitment_len(profile: GroupCommitPhaseParams) -> Result<usize, CompressError> {
    let coefficients = profile.outer_compression_plan().map_err(failed)?.terminal_coefficients();
    let zeros = CommittedGroup::new(profile, Commitment::new(RingVec::from_coeffs(alloc::vec![base(Fq::ZERO); coefficients]))).map_err(failed)?;
    Ok(bytes_of(&zeros)?.len())
}
