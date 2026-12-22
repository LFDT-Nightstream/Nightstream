//! # Akita's verifier: the setup from Akita's seed, then one batched opening
//!
//! Ported from SuperNeo at commit `b4e170d`, `crates/ns-compress/src/akita/verifier.rs`
//! (Apache-2.0; see `NOTICE`). Only the names of our types and the error differ.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use akita_config::ResolvedScheduleRow;
use akita_params::{BasisMode, SetupMode, verifier_setup_matrix_capacity_for_schedule};
use akita_types::{AkitaExpandedSetup, AkitaSetupDescriptor, AkitaVerifierSetup, GroupBatchStatement, OpeningClaims, PolynomialGroupClaims, derive_public_matrix_prefix, sample_akita_setup_seed};
use akita_verifier::{AkitaVerifier, SetupPolicy};
use pgl_arith::E;

use super::{AkitaSetupMode, Config, DirectConfig, Polynomial, Schedules, Shape, commitment, commitment_len, extension, failed, fresh_commitment_len, fresh_profile, fresh_row, on_large_stacks, profile, row, setup_prefixes};
use crate::compress::CompressError;

pub(crate) struct Opening<'a> {
    pub(crate) commitment: &'a [u8],
    pub(crate) point: &'a [E],
    pub(crate) value: E,
}

enum VerifierScheme {
    Recursive(AkitaVerifier<Config>),
    Direct(AkitaVerifier<DirectConfig>),
}

pub(crate) struct Verifier {
    row: ResolvedScheduleRow,
    verifier: VerifierScheme,
}

impl Verifier {
    /// The verifier of one row, with Akita's public matrix derived from Akita's seed and checked
    /// against the setup's commitments `prefixes`.
    pub(crate) fn new(schedules: &'static Schedules, shape: Shape, prefixes: &[u8]) -> Result<Self, CompressError> {
        let seed = sample_akita_setup_seed();
        let max_num_vars = shape.key.max(shape.witness).max(shape.inverse);
        match schedules.setup_mode {
            AkitaSetupMode::Recursive => {
                let catalog = schedules.catalog_for::<Config>()?;
                let row = row(&catalog, shape)?.clone();
                let layout = row.profiles().opening_layout().map_err(failed)?;
                let elements = verifier_setup_matrix_capacity_for_schedule(row.schedule(), &layout, SetupMode::Check).map_err(failed)?.num_field_elements;
                let descriptor = AkitaSetupDescriptor { max_num_vars, max_num_batched_polys: 3, num_field_elements: elements, setup_seed: seed.clone() };
                let verifier = on_large_stacks(|| {
                    let expanded = AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(descriptor, derive_public_matrix_prefix(elements, &seed));
                    let setup = AkitaVerifierSetup::from_parts(Arc::new(expanded), setup_prefixes(prefixes)?).map_err(failed)?;
                    AkitaVerifier::for_selection(setup, catalog, row.selection(), None, akita_verifier::SetupMode::Check).map_err(failed)
                })?;
                Ok(Self { row, verifier: VerifierScheme::Recursive(verifier) })
            }
            AkitaSetupMode::Direct => {
                let catalog = schedules.catalog_for::<DirectConfig>()?;
                let row = row(&catalog, shape)?.clone();
                let layout = row.profiles().opening_layout().map_err(failed)?;
                let elements = verifier_setup_matrix_capacity_for_schedule(row.schedule(), &layout, SetupMode::Check).map_err(failed)?.num_field_elements;
                let descriptor = AkitaSetupDescriptor { max_num_vars, max_num_batched_polys: 3, num_field_elements: elements, setup_seed: seed.clone() };
                let verifier = on_large_stacks(|| {
                    let expanded = AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(descriptor, derive_public_matrix_prefix(elements, &seed));
                    let setup = AkitaVerifierSetup::from_parts(Arc::new(expanded), setup_prefixes(prefixes)?).map_err(failed)?;
                    AkitaVerifier::for_selection(setup, catalog, row.selection(), None, akita_verifier::SetupMode::Check).map_err(failed)
                })?;
                Ok(Self { row, verifier: VerifierScheme::Direct(verifier) })
            }
        }
    }

    /// The verifier of one single-group fresh row, with Akita's public matrix derived from Akita's
    /// seed and checked against the setup's commitments `prefixes`.
    pub(crate) fn new_fresh(schedules: &'static Schedules, witness_vars: usize, prefixes: &[u8]) -> Result<Self, CompressError> {
        let seed = sample_akita_setup_seed();
        let max_num_vars = schedules.key_vars.max(witness_vars);
        match schedules.setup_mode {
            AkitaSetupMode::Recursive => {
                let catalog = schedules.catalog_for::<Config>()?;
                let row = fresh_row(&catalog, witness_vars)?.clone();
                let layout = row.profiles().opening_layout().map_err(failed)?;
                let elements = verifier_setup_matrix_capacity_for_schedule(row.schedule(), &layout, SetupMode::Check).map_err(failed)?.num_field_elements;
                let descriptor = AkitaSetupDescriptor { max_num_vars, max_num_batched_polys: 1, num_field_elements: elements, setup_seed: seed.clone() };
                let verifier = on_large_stacks(|| {
                    let expanded = AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(descriptor, derive_public_matrix_prefix(elements, &seed));
                    let setup = AkitaVerifierSetup::from_parts(Arc::new(expanded), setup_prefixes(prefixes)?).map_err(failed)?;
                    AkitaVerifier::for_selection(setup, catalog, row.selection(), None, akita_verifier::SetupMode::Check).map_err(failed)
                })?;
                Ok(Self { row, verifier: VerifierScheme::Recursive(verifier) })
            }
            AkitaSetupMode::Direct => {
                let catalog = schedules.catalog_for::<DirectConfig>()?;
                let row = fresh_row(&catalog, witness_vars)?.clone();
                let layout = row.profiles().opening_layout().map_err(failed)?;
                let elements = verifier_setup_matrix_capacity_for_schedule(row.schedule(), &layout, SetupMode::Check).map_err(failed)?.num_field_elements;
                let descriptor = AkitaSetupDescriptor { max_num_vars, max_num_batched_polys: 1, num_field_elements: elements, setup_seed: seed.clone() };
                let verifier = on_large_stacks(|| {
                    let expanded = AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(descriptor, derive_public_matrix_prefix(elements, &seed));
                    let setup = AkitaVerifierSetup::from_parts(Arc::new(expanded), setup_prefixes(prefixes)?).map_err(failed)?;
                    AkitaVerifier::for_selection(setup, catalog, row.selection(), None, akita_verifier::SetupMode::Check).map_err(failed)
                })?;
                Ok(Self { row, verifier: VerifierScheme::Direct(verifier) })
            }
        }
    }

    pub(crate) fn fresh_commitment_len(&self) -> Result<usize, CompressError> {
        fresh_commitment_len(&self.row)
    }

    pub(crate) fn verify_fresh(&self, opening: Opening<'_>, proof: &[u8], session: &[u8]) -> Result<(), CompressError> {
        let commitment = commitment(opening.commitment)?;
        if commitment.profile() != fresh_profile(&self.row) {
            return Err(CompressError::Rejected("an Akita commitment has another profile"));
        }
        let point: Vec<_> = opening.point.iter().copied().map(extension).collect();
        let groups = vec![PolynomialGroupClaims::new(point, vec![extension(opening.value)], &commitment).map_err(failed)?];
        let claims = OpeningClaims::from_groups(groups).map_err(failed)?;
        let statement = GroupBatchStatement::new(self.row.selection(), claims).map_err(failed)?;
        on_large_stacks(|| match &self.verifier {
            VerifierScheme::Recursive(verifier) => verifier.batched_verify(proof, session, statement, BasisMode::Lagrange, SetupPolicy::Check(None)),
            VerifierScheme::Direct(verifier) => verifier.batched_verify(proof, session, statement, BasisMode::Lagrange, SetupPolicy::Check(None)),
        }
        .map_err(|_| CompressError::Rejected("the Akita opening fails")))
    }

    /// The bytes of a commitment to this polynomial of the row.
    pub(crate) fn commitment_len(&self, polynomial: Polynomial) -> Result<usize, CompressError> {
        commitment_len(&self.row, polynomial)
    }

    /// Checks one proof that the key, `W` and `V`, in this order, have the openings' values.
    pub(crate) fn verify(&self, openings: [Opening<'_>; 3], proof: &[u8], session: &[u8]) -> Result<(), CompressError> {
        let order = [Polynomial::Key, Polynomial::Witness, Polynomial::Inverse];
        let mut commitments = Vec::with_capacity(openings.len());
        for (opening, polynomial) in openings.iter().zip(order) {
            let commitment = commitment(opening.commitment)?;
            if commitment.profile() != profile(&self.row, polynomial) {
                return Err(CompressError::Rejected("an Akita commitment has another profile"));
            }
            commitments.push(commitment);
        }
        let groups = openings
            .iter()
            .zip(&commitments)
            .map(|(opening, commitment)| {
                let point: Vec<_> = opening.point.iter().copied().map(extension).collect();
                PolynomialGroupClaims::new(point, vec![extension(opening.value)], commitment).map_err(failed)
            })
            .collect::<Result<Vec<_>, CompressError>>()?;
        let claims = OpeningClaims::from_groups(groups).map_err(failed)?;
        let statement = GroupBatchStatement::new(self.row.selection(), claims).map_err(failed)?;
        on_large_stacks(|| match &self.verifier {
            VerifierScheme::Recursive(verifier) => verifier.batched_verify(proof, session, statement, BasisMode::Lagrange, SetupPolicy::Check(None)),
            VerifierScheme::Direct(verifier) => verifier.batched_verify(proof, session, statement, BasisMode::Lagrange, SetupPolicy::Check(None)),
        }
        .map_err(|_| CompressError::Rejected("the Akita opening fails")))
    }
}
