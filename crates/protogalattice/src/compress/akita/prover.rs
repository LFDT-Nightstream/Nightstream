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

use super::{AkitaSetupMode, Base, Extension, Polynomial, Schedules, Shape, base, extension, failed, on_large_stacks};
#[allow(clippy::duplicate_mod, reason = "Akita’s prover fork and upstream verifier must instantiate their own schedule types.")]
#[path = "schedule.rs"]
mod schedule;
use schedule::{Config, DirectConfig, catalog_files, catalog_for, commitment_len, fresh_commitment_len, fresh_profile, fresh_row, profile, row};
use crate::compress::CompressError;

pub(crate) const SHARED_WORDS_ALIGN: usize =
    params::SUPPORTED_COMMITMENT_RING_DIMS[params::SUPPORTED_COMMITMENT_RING_DIMS.len() - 1];

enum Scheme {
    Recursive(AkitaCommitmentScheme<Config>),
    Direct(AkitaCommitmentScheme<DirectConfig>),
}

macro_rules! with_scheme {
    ($self:expr, |$scheme:ident, $cfg:ident| $body:expr) => {
        match &$self.scheme {
            Scheme::Recursive($scheme) => {
                type $cfg = Config;
                $body
            }
            Scheme::Direct($scheme) => {
                type $cfg = DirectConfig;
                $body
            }
        }
    };
}

pub(crate) struct Prover {
    scheme: Scheme,
    setup: AkitaProverSetup<Base>,
    backend: Arc<CpuBackend<Base, Extension>>,
    empty_lookup: std::sync::Mutex<Option<(Shape, Committed)>>,
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    metal_probes: bool,
}

#[derive(Clone)]
pub(crate) struct Committed {
    commitment: CommittedGroup<Base>,
    handle: CommitmentHandle<Base, Extension>,
    pub(crate) bytes: Vec<u8>,
}

impl Prover {
    pub(crate) fn new(schedules: &Schedules) -> Result<Self, CompressError> {
        on_large_stacks(|| {
            let max_vars = schedules.rows.iter().fold(schedules.key_vars, |max, &(witness, inverse)| max.max(witness).max(inverse));
            let (scheme, setup) = match schedules.setup_mode {
                AkitaSetupMode::Recursive => {
                    let scheme = AkitaCommitmentScheme::new(catalog_for::<Config>(schedules)?);
                    let setup = scheme.setup_prover(max_vars, 3).map_err(failed)?;
                    (Scheme::Recursive(scheme), setup)
                }
                AkitaSetupMode::Direct => {
                    let scheme = AkitaCommitmentScheme::new(catalog_for::<DirectConfig>(schedules)?);
                    let setup = scheme.setup_prover(max_vars, 3).map_err(failed)?;
                    (Scheme::Direct(scheme), setup)
                }
            };
            let backend = Arc::new(CpuBackend::new(setup.expanded.clone()).map_err(failed)?);
            Ok(Self {
                scheme, setup, backend, empty_lookup: Default::default(),
                #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
                metal_probes: true,
            })
        })
    }

    #[cfg(all(feature = "metal", target_arch = "aarch64", target_os = "macos"))]
    pub(crate) fn disable_metal_probes(&mut self) {
        self.metal_probes = false;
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

    pub(crate) fn commit_shared_witness(&self, shape: Shape, digits: Arc<Vec<i8>>, prefix: usize) -> Result<Committed, CompressError> {
        struct Shared(Arc<Vec<i8>>);
        impl akita_pcs::custom_source::SignedBlockDecoder for Shared {
            fn decode_i8(&self, start: usize, out: &mut [i8]) {
                out.copy_from_slice(&self.0[start..start + out.len()]);
            }
        }
        on_large_stacks(|| {
            let poly = if std::env::var_os("PGL_RESIDENT_W").is_some() {
                akita_pcs::custom_source::SignedBlockPoly::shared_i8_prefix(digits, prefix, shape.witness)
            } else {
                akita_pcs::custom_source::SignedBlockPoly::decoded_i8(Arc::new(Shared(digits)), prefix, shape.witness)
            }
            .map_err(failed)?;
            let source = self.backend.import_source(vec![poly]).map_err(failed)?;
            self.commit_source(shape, Polynomial::Witness, source)
        })
    }

    pub(crate) fn commit_packed_witness(&self, shape: Shape, packed: Vec<u8>, len: usize) -> Result<Committed, CompressError> {
        on_large_stacks(|| {
            let poly = akita_pcs::custom_source::SignedBlockPoly::decoded_i8(Arc::new(PackedDigits(packed)), len, shape.witness).map_err(failed)?;
            let source = self.backend.import_source(vec![poly]).map_err(failed)?;
            self.commit_source(shape, Polynomial::Witness, source)
        })
    }

    pub(crate) fn commit_signed_witness(&self, shape: Shape, digits: Vec<i8>) -> Result<Committed, CompressError> {
        on_large_stacks(|| {
            let poly = akita_pcs::custom_source::SignedBlockPoly::i8(digits, shape.witness).map_err(failed)?;
            let source = self.backend.import_source(vec![poly]).map_err(failed)?;
            self.commit_source(shape, Polynomial::Witness, source)
        })
    }

    pub(crate) fn commit_fresh_signed_witness(&self, witness_vars: usize, digits: Vec<i8>) -> Result<Committed, CompressError> {
        on_large_stacks(|| {
            let poly = akita_pcs::custom_source::SignedBlockPoly::i8(digits, witness_vars).map_err(failed)?;
            let source = self.backend.import_source(vec![poly]).map_err(failed)?;
            with_scheme!(self, |scheme, _Cfg| {
                let schedules = scheme.schedules();
                let profile = fresh_profile(fresh_row(schedules, witness_vars)?);
                let CommitOutput { committed_group, private_handle } = self.backend.commit(schedules, &source, GroupContext::explicit(profile)).map_err(failed)?;
                Ok(Committed { bytes: bytes_of(&committed_group)?, commitment: committed_group, handle: private_handle })
            })
        })
    }

    pub(crate) fn commit_fresh_witness_words(&self, witness_vars: usize, words: Arc<Vec<u64>>) -> Result<Committed, CompressError> {
        on_large_stacks(|| {
            let poly = DensePoly::from_shared_canonical_u64_prefix(witness_vars, words).map_err(failed)?;
            let source = self.backend.import_source(vec![poly]).map_err(failed)?;
            with_scheme!(self, |scheme, _Cfg| {
                let schedules = scheme.schedules();
                let profile = fresh_profile(fresh_row(schedules, witness_vars)?);
                let CommitOutput { committed_group, private_handle } = self.backend.commit(schedules, &source, GroupContext::explicit(profile)).map_err(failed)?;
                Ok(Committed { bytes: bytes_of(&committed_group)?, commitment: committed_group, handle: private_handle })
            })
        })
    }

    pub(crate) fn fresh_commitment_len(&self, witness_vars: usize) -> Result<usize, CompressError> {
        with_scheme!(self, |scheme, _Cfg| fresh_commitment_len(fresh_row(scheme.schedules(), witness_vars)?))
    }

    pub(crate) fn open_fresh(&self, committed: Committed, point: &[E], value: E, session: &[u8]) -> Result<Vec<u8>, CompressError> {
        let point: Vec<_> = point.iter().copied().map(extension).collect();
        let groups = vec![PolynomialGroupClaims::new(point, vec![extension(value)], committed.commitment).map_err(failed)?];
        let claims = OpeningClaims::from_groups(groups).map_err(failed)?;
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        let metal = self.metal_probes.then(|| self.backend.with_metal_kernels());
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        let backend = metal.as_ref().unwrap_or(&self.backend);
        #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
        let backend = &*self.backend;
        with_scheme!(self, |scheme, Cfg| {
            let opening = SelectedProverOpeningData::from_committed_claims::<Cfg>(claims, vec![committed.handle], scheme.schedules()).map_err(failed)?;
            on_large_stacks(|| scheme.batched_prove(&self.setup, opening, backend, session, BasisMode::Lagrange).map_err(failed))
        })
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
        let profile = with_scheme!(self, |scheme, _Cfg| *profile(row(scheme.schedules(), shape)?, polynomial));
        on_large_stacks(|| {
            let poly = make()?;
            let key = polynomial == Polynomial::Key && profile.inner.matrix.ring_dimension() == 2048 && profile.inner_digits() == params::GadgetDigits::new(16, 4);
            let poly = if key {
                poly.with_fixed_fold_ntt_2048(profile.blocks.positions_per_block).map_err(failed)?
            } else {
                poly
            };
            // Akita clones canonical sources and their prepared cache by reference.
            let rows = (key && shared_words && std::env::var_os("PGL_METAL_KEY_FOLD").as_deref() == Some(std::ffi::OsStr::new("1")))
                .then(|| poly.clone());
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
        let committed = on_large_stacks(|| {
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
        with_scheme!(self, |scheme, _Cfg| {
            let schedules = scheme.schedules();
            let profile = profile(row(schedules, shape)?, polynomial);
            let CommitOutput { committed_group, private_handle } = self.backend.commit(schedules, &source, GroupContext::explicit(profile)).map_err(failed)?;
            Ok(Committed { bytes: bytes_of(&committed_group)?, commitment: committed_group, handle: private_handle })
        })
    }

    /// The bytes of a commitment to this polynomial of the row of `shape`.
    pub(crate) fn commitment_len(&self, shape: Shape, polynomial: Polynomial) -> Result<usize, CompressError> {
        with_scheme!(self, |scheme, _Cfg| commitment_len(row(scheme.schedules(), shape)?, polynomial))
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
        with_scheme!(self, |_scheme, Cfg| {
            let sub_catalog = catalog_files::<Cfg>(files, Some(schedules.key_vars))?;
            let req = config::SetupRequirements::from_catalog::<Cfg>(&sub_catalog, max_vars, 3).map_err(failed)?;
            let allowed = req.prefix_slot_ids();
            let mut registry = SetupPrefixVerifierRegistry::new(self.setup.expanded.descriptor().setup_seed.clone());
            for slot in self.setup.prefix_slots.verifier_slots() {
                if allowed.contains(&slot.id) {
                    registry.insert(slot).map_err(failed)?;
                }
            }
            bytes_of(&registry)
        })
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
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        let metal = self.metal_probes.then(|| self.backend.with_metal_kernels());
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        let backend = metal.as_ref().unwrap_or(&self.backend);
        #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
        let backend = &*self.backend;
        with_scheme!(self, |scheme, Cfg| {
            let opening = SelectedProverOpeningData::from_committed_claims::<Cfg>(claims, handles, scheme.schedules()).map_err(failed)?;
            let prove = || scheme.batched_prove(&self.setup, opening, backend, session, BasisMode::Lagrange).map_err(failed);
            if let Some(threads) = std::env::var("PGL_OPEN_WORKERS").ok().and_then(|n| n.parse::<usize>().ok()).filter(|n| *n > 0) {
                static OPEN: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
                let pool =
                    OPEN.get_or_init(|| rayon::ThreadPoolBuilder::new().num_threads(threads).stack_size(64 << 20).build().expect("opening thread pool"));
                return pool.install(prove);
            }
            on_large_stacks(prove)
        })
    }
}

struct PackedDigits(Vec<u8>);

impl akita_pcs::custom_source::SignedBlockDecoder for PackedDigits {
    fn decode_i8(&self, start: usize, out: &mut [i8]) {
        let digit = |i: usize| ((self.0[i / 4] << (6 - 2 * (i % 4))) as i8) >> 6;
        let head = ((4 - start % 4) % 4).min(out.len());
        let (left, rest) = out.split_at_mut(head);
        for (i, value) in left.iter_mut().enumerate() {
            *value = digit(start + i);
        }
        let (groups, tail) = rest.as_chunks_mut::<4>();
        let first = start + head;
        for (dst, &byte) in groups.iter_mut().zip(&self.0[first / 4..]) {
            *dst = [(byte << 6) as i8 >> 6, (byte << 4) as i8 >> 6, (byte << 2) as i8 >> 6, byte as i8 >> 6];
        }
        let end = first + groups.len() * 4;
        for (i, value) in tail.iter_mut().enumerate() {
            *value = digit(end + i);
        }
    }
}

fn bytes_of(value: &impl AkitaSerialize) -> Result<Vec<u8>, CompressError> {
    let mut bytes = Vec::new();
    value.serialize_compressed(&mut bytes).map_err(failed)?;
    Ok(bytes)
}

#[cfg(test)]
mod packed_digit_tests {
    use super::PackedDigits;
    use akita_pcs::custom_source::SignedBlockDecoder;

    #[test]
    fn decodes_unaligned_signed_digits_through_the_last_byte() {
        let sequence = [1i8, -1, 0, -1, 1, 0, 1, 1, -1, -1, 1, 0, 0, 1, -1, 0, 1];
        let decoder =
            PackedDigits(sequence.chunks(4).map(|chunk| chunk.iter().enumerate().fold(0, |n, (i, x)| n | ((*x as u8 & 3) << (2 * i)))).collect());
        for first in 0..=sequence.len() {
            for end in first..=sequence.len() {
                let mut got = alloc::vec![5; end-first];
                decoder.decode_i8(first, &mut got);
                assert_eq!(got, sequence[first..end]);
            }
        }
    }
}
