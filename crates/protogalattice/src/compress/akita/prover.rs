//! # Akita's prover: commitments and one batched opening
//!
//! Ported from SuperNeo at commit `171967cc`, `crates/ns-compress/src/akita/prover.rs`
//! (Apache-2.0; see `NOTICE`).

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use prover_akita_config as config;
use prover_akita_params::{self as params, BasisMode};
use prover_akita_types as types;
use akita_pcs::{
    AkitaSerialize, AkitaCommitmentScheme, AkitaProverSetup, CommitOutput, CommitmentHandle, CpuBackend, DensePoly, FieldRunPoly, GroupContext, OpeningClaims, PolynomialGroupClaims, SelectedProverOpeningData, SourceHandle,
};
use types::{CommittedGroup, SetupPrefixVerifierRegistry};
use pgl_arith::E;

use super::{Base, Extension, Polynomial, Schedules, Shape, base, extension, failed};
use crate::support::par::Workers;
#[allow(clippy::duplicate_mod, reason = "Akita’s prover fork and upstream verifier must instantiate their own schedule types.")]
#[path = "schedule.rs"]
mod schedule;
use schedule::{Config, catalog, catalog_files, commitment_len, fresh_commitment_len, fresh_profile, fresh_row, profile, row};
use crate::compress::{CompressError, Metal, ProverOptions};

pub(crate) const SHARED_WORDS_ALIGN: usize =
    params::SUPPORTED_COMMITMENT_RING_DIMS[params::SUPPORTED_COMMITMENT_RING_DIMS.len() - 1];

pub(crate) struct Prover {
    scheme: AkitaCommitmentScheme<Config>,
    setup: AkitaProverSetup<Base>,
    backend: Arc<CpuBackend<Base, Extension>>,
    empty_lookup: std::sync::Mutex<Option<(Shape, Committed)>>,
    pub(crate) metal_with_cpu_fallback: bool,
    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) metal_sumcheck: Option<pgl_metal::ProductSumcheck>,
    pub(crate) workers: Workers,
}

#[derive(Clone)]
pub(crate) struct Committed {
    commitment: CommittedGroup<Base>,
    handle: CommitmentHandle<Base, Extension>,
    pub(crate) bytes: Vec<u8>,
}

impl Prover {
    pub(crate) fn new(schedules: &Schedules, options: ProverOptions) -> Result<Self, CompressError> {
        #[cfg(not(all(feature = "metal", target_os = "macos", target_arch = "aarch64")))]
        if options.metal == Metal::Required {
            return Err(CompressError::Metal("Metal compression requires Apple Silicon macOS and the metal feature".into()));
        }
        #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
        let metal_sumcheck = (options.metal == Metal::Required)
            .then(pgl_metal::ProductSumcheck::new)
            .transpose()
            .map_err(CompressError::Metal)?;
        let workers = Workers::new(options.workers).map_err(failed)?;
        workers.clone().run(|| {
            let scheme = AkitaCommitmentScheme::new(catalog(schedules)?);
            let max_vars = schedules.rows.iter().fold(schedules.key_vars, |max, &(witness, inverse)| max.max(witness).max(inverse));
            let setup = scheme.setup_prover(max_vars, 3).map_err(failed)?;
            let backend = Arc::new(CpuBackend::new(setup.expanded.clone()).map_err(failed)?);
            Ok(Self {
                scheme,
                setup,
                backend,
                empty_lookup: Default::default(),
                metal_with_cpu_fallback: cfg!(all(target_arch = "aarch64", target_os = "macos")) && options.metal == Metal::Auto,
                #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
                metal_sumcheck,
                workers,
            })
        })
    }

    /// The commitment to the polynomial whose first cells are `prefix` and whose others are zero.
    #[cfg(test)]
    pub(crate) fn commit(&self, shape: Shape, polynomial: Polynomial, prefix: Vec<Base>) -> Result<Committed, CompressError> {
        let vars = match polynomial {
            Polynomial::Key => shape.key,
            Polynomial::Witness => shape.witness,
            Polynomial::Inverse => shape.inverse,
        };
        self.commit_poly(shape, polynomial, false, || {
            DensePoly::from_field_prefix(vars, prefix).map_err(failed)
        }).map(|(committed, _)| committed)
    }

    pub(crate) fn commit_words(&self, shape: Shape, polynomial: Polynomial, words: Arc<Vec<u64>>) -> Result<Committed, CompressError> {
        let vars = match polynomial {
            Polynomial::Key => shape.key,
            Polynomial::Witness => shape.witness,
            Polynomial::Inverse => shape.inverse,
        };
        self.commit_poly(shape, polynomial, true, || {
            DensePoly::from_shared_canonical_u64_prefix(vars, words).map_err(failed)
        }).map(|(committed, _)| committed)
    }

    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn commit_shared_witness(&self, shape: Shape, digits: Arc<Vec<i8>>, prefix: usize) -> Result<Committed, CompressError> {
        struct Shared(Arc<Vec<i8>>);
        impl akita_pcs::custom_source::SignedBlockDecoder for Shared {
            fn decode_i8(&self, start: usize, out: &mut [i8]) {
                out.copy_from_slice(&self.0[start..start + out.len()]);
            }
        }
        self.workers.run(|| {
            let poly = akita_pcs::custom_source::SignedBlockPoly::decoded_i8(Arc::new(Shared(digits)), prefix, shape.witness).map_err(failed)?;
            let source = self.backend.import_source(vec![poly]).map_err(failed)?;
            self.commit_source(shape, Polynomial::Witness, source)
        })
    }

    pub(crate) fn commit_signed_witness(&self, shape: Shape, digits: Vec<i8>) -> Result<Committed, CompressError> {
        self.workers.run(|| {
            let poly = akita_pcs::custom_source::SignedBlockPoly::i8(digits, shape.witness).map_err(failed)?;
            let source = self.backend.import_source(vec![poly]).map_err(failed)?;
            self.commit_source(shape, Polynomial::Witness, source)
        })
    }

    pub(crate) fn commit_fresh_signed_witness(&self, witness_vars: usize, digits: Vec<i8>) -> Result<Committed, CompressError> {
        self.workers.run(|| {
            let poly = akita_pcs::custom_source::SignedBlockPoly::i8(digits, witness_vars).map_err(failed)?;
            let source = self.backend.import_source(vec![poly]).map_err(failed)?;
            let schedules = self.scheme.schedules();
            let profile = fresh_profile(fresh_row(schedules, witness_vars)?);
            let CommitOutput { committed_group, private_handle } = self.backend.commit(schedules, &source, GroupContext::explicit(profile)).map_err(failed)?;
            Ok(Committed { bytes: bytes_of(&committed_group)?, commitment: committed_group, handle: private_handle })
        })
    }

    pub(crate) fn commit_fresh_witness_words(&self, witness_vars: usize, words: Arc<Vec<u64>>) -> Result<Committed, CompressError> {
        self.workers.run(|| {
            let poly = DensePoly::from_shared_canonical_u64_prefix(witness_vars, words).map_err(failed)?;
            let source = self.backend.import_source(vec![poly]).map_err(failed)?;
            let schedules = self.scheme.schedules();
            let profile = fresh_profile(fresh_row(schedules, witness_vars)?);
            let CommitOutput { committed_group, private_handle } = self.backend.commit(schedules, &source, GroupContext::explicit(profile)).map_err(failed)?;
            Ok(Committed { bytes: bytes_of(&committed_group)?, commitment: committed_group, handle: private_handle })
        })
    }

    pub(crate) fn fresh_commitment_len(&self, witness_vars: usize) -> Result<usize, CompressError> {
        fresh_commitment_len(fresh_row(self.scheme.schedules(), witness_vars)?)
    }

    pub(crate) fn open_fresh(&self, committed: Committed, point: &[E], value: E, session: &[u8]) -> Result<Vec<u8>, CompressError> {
        let point: Vec<_> = point.iter().copied().map(extension).collect();
        let groups = vec![PolynomialGroupClaims::new(point, vec![extension(value)], committed.commitment).map_err(failed)?];
        let claims = OpeningClaims::from_groups(groups).map_err(failed)?;
        let opening = SelectedProverOpeningData::from_committed_claims::<Config>(claims, vec![committed.handle], self.scheme.schedules()).map_err(failed)?;
        self.prove_opening(opening, session)
    }

    fn prove_opening(&self, opening: SelectedProverOpeningData<'_, Extension, CommitmentHandle<Base, Extension>, Base>, session: &[u8]) -> Result<Vec<u8>, CompressError> {
        let metal = self.metal_with_cpu_fallback.then(|| self.backend.with_metal_kernels());
        let backend = metal.as_ref().unwrap_or(&self.backend);
        self.workers.run(|| self.scheme.batched_prove(&self.setup, opening, backend, session, BasisMode::Lagrange).map_err(failed))
    }

    pub(crate) fn commit_key_words(
        &self,
        shape: Shape,
        words: Arc<Vec<u64>>,
    ) -> Result<(Committed, Option<DensePoly<Base>>), CompressError> {
        self.commit_poly(shape, Polynomial::Key, true, || {
            DensePoly::from_shared_canonical_u64_prefix(shape.key, words).map_err(failed)
        })
    }

    fn commit_poly(
        &self,
        shape: Shape,
        polynomial: Polynomial,
        shared_words: bool,
        make: impl FnOnce() -> Result<DensePoly<Base>, CompressError> + Send,
    ) -> Result<(Committed, Option<DensePoly<Base>>), CompressError> {
        let schedules = self.scheme.schedules();
        let profile = profile(row(schedules, shape)?, polynomial);
        self.workers.run(|| {
            let poly = make()?;
            let key = polynomial == Polynomial::Key && profile.inner.matrix.ring_dimension() == 2048 && profile.inner_digits() == params::GadgetDigits::new(16, 4);
            let poly = if key {
                poly.with_fixed_fold_ntt_2048(profile.blocks.positions_per_block).map_err(failed)?
            } else {
                poly
            };
            // Akita clones canonical sources and their prepared cache by reference.
            let rows = (key && shared_words && self.metal_with_cpu_fallback).then(|| poly.clone());
            let source = self.backend.import_source(vec![poly]).map_err(failed)?;
            Ok((self.commit_source(shape, polynomial, source)?, rows))
        })
    }

    pub(crate) fn commit_lookup(&self, shape: Shape, width: usize, codes: Arc<Vec<u16>>, columns: Vec<Vec<Base>>) -> Result<Committed, CompressError> {
        let empty = columns.is_empty();
        if empty && let Some((cached_shape, cached)) = self.empty_lookup.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
            && *cached_shape == shape
        {
            return Ok(cached.clone());
        }
        let committed = self.workers.run(|| {
            let poly = if empty {
                FieldRunPoly::new(shape.inverse, vec![])
            } else {
                FieldRunPoly::from_lookup_columns(shape.inverse, width, codes, columns)
            }.map_err(failed)?;
            let source = self.backend.import_source(vec![poly]).map_err(failed)?;
            self.commit_source(shape, Polynomial::Inverse, source)
        })?;
        if empty {
            *self.empty_lookup.lock().unwrap_or_else(|e| e.into_inner()) = Some((shape, committed.clone()));
        }
        Ok(committed)
    }

    fn commit_source(&self, shape: Shape, polynomial: Polynomial, source: SourceHandle<Base, Extension>) -> Result<Committed, CompressError> {
        let schedules = self.scheme.schedules();
        let profile = profile(row(schedules, shape)?, polynomial);
        let CommitOutput { committed_group, private_handle } = self.backend.commit(schedules, &source, GroupContext::explicit(profile)).map_err(failed)?;
        Ok(Committed { bytes: bytes_of(&committed_group)?, commitment: committed_group, handle: private_handle })
    }

    /// The bytes of a commitment to this polynomial of the row of `shape`.
    pub(crate) fn commitment_len(&self, shape: Shape, polynomial: Polynomial) -> Result<usize, CompressError> {
        commitment_len(row(self.scheme.schedules(), shape)?, polynomial)
    }

    /// The commitments of Akita's setup for the multi-step catalog `schedules.files` (matching the
    /// pinned `.vk` bytes without adding fresh-only prefix slots).
    pub(crate) fn setup_prefixes(&self, schedules: &Schedules) -> Result<Vec<u8>, CompressError> {
        self.setup_prefixes_for(schedules, schedules.files)
    }

    #[cfg(test)]
    pub(crate) fn fresh_setup_prefixes(&self, schedules: &Schedules) -> Result<Vec<u8>, CompressError> {
        self.setup_prefixes_for(schedules, &[schedules.fresh_file])
    }

    fn setup_prefixes_for(&self, schedules: &Schedules, files: &[&[u8]]) -> Result<Vec<u8>, CompressError> {
        let max_vars = schedules.rows.iter().fold(schedules.key_vars, |max, &(witness, inverse)| max.max(witness).max(inverse));
        let sub_catalog = catalog_files(files)?;
        let req = config::SetupRequirements::from_catalog::<Config>(&sub_catalog, max_vars, 3).map_err(failed)?;
        let allowed = req.prefix_slot_ids();
        let mut registry = SetupPrefixVerifierRegistry::new(self.setup.expanded.descriptor().setup_seed.clone());
        for slot in self.setup.prefix_slots.verifier_slots() {
            if allowed.contains(&slot.id) {
                registry.insert(slot).map_err(failed)?;
            }
        }
        bytes_of(&registry)
    }

    /// One proof that the key, `W` and `V`, in this order, have these values at these points.
    /// `point[i]` binds bit `i` of the cell index.
    pub(crate) fn open(&self, openings: [(Committed, &[E], E); 3], session: &[u8]) -> Result<Vec<u8>, CompressError> {
        let mut handles = Vec::with_capacity(openings.len());
        let mut groups = Vec::with_capacity(openings.len());
        for (committed, point, value) in openings {
            let point: Vec<_> = point.iter().copied().map(extension).collect();
            groups.push(PolynomialGroupClaims::new(point, vec![extension(value)], committed.commitment).map_err(failed)?);
            handles.push(committed.handle);
        }
        let claims = OpeningClaims::from_groups(groups).map_err(failed)?;
        let opening = SelectedProverOpeningData::from_committed_claims::<Config>(claims, handles, self.scheme.schedules()).map_err(failed)?;
        self.prove_opening(opening, session)
    }
}

fn bytes_of(value: &impl AkitaSerialize) -> Result<Vec<u8>, CompressError> {
    let mut bytes = Vec::new();
    value.serialize_compressed(&mut bytes).map_err(failed)?;
    Ok(bytes)
}
