//! # The Ajtai key as one committed polynomial (DR-028, section 4; `Implementation/Folding/Lane/Computation/Compress.lean`'s `keyOf`,
//! `Implementation/Compression/Algebra/Key.lean`'s `keyTable`, `folded`, `weightTable` and `weightAt`;
//! `Proofs/Compression/Algebra/Point.lean`'s `rowPoint` and `rowScale`)
//!
//! Ported from SuperNeo at commit `b4e170d`, `crates/ns-compress/src/key.rs` (Apache-2.0; see
//! `NOTICE`). It holds the key polynomial, the prover key that commits it once, the verification
//! key that holds the commitment, the key's fold and the weights of its sum-check. The key is ours,
//! DR-011's from a seed (`support::commitment::key_elements`), not SuperNeo's, and the prover key folds
//! those cells when shared, otherwise from the seed. Akita's commitment to the key keeps the cells, 4.6 GB at
//! v1, for the opening.
//!
//! **The key polynomial.** Cell `h + 64 j + 64 · blocks · i` is coefficient `h` of key element
//! `(i, j)`. So it has 6 lane variables, then the blocks' variables, then 5 row variables for the
//! κ = 17 rows of DR-030's step, padded to 32 rows of zeros (`rowVars = 5`, `κ ≤ 2^rowVars`). At
//! v1's `2^19` blocks it has `6 + 19 + 5 = 30` variables, and its `17 · 2^25` cells take 4.6 GB
//! (computed).
//!
//! **The verification key.** The bytes are `PGL-COMPRESS-VK1`, then the blocks as 8 bytes, then the
//! key's commitment and the commitments of Akita's setup, each after its length as 8 bytes, all
//! little-endian. A verifier accepts only bytes pinned here, so it never commits the key. The pins
//! are `artifacts/key20.vk` for the tests' 512 blocks and `artifacts/key30.vk` for v1's `2^19`,
//! both of the key of [`SEED`].

use alloc::sync::Arc;
#[cfg(feature = "prover")]
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use std::sync::OnceLock;

use pgl_arith::{D, E};
#[cfg(feature = "prover")]
use pgl_arith::{Fq, Rq};
#[cfg(feature = "prover")]
use rayon::prelude::*;

use super::CompressError;
#[cfg(feature = "prover")]
use super::akita::prover::{Committed, Prover};
use super::akita::verifier::Verifier;
use super::akita::{AkitaSetupMode, SCHEDULES, Schedules, Shape};
#[cfg(feature = "prover")]
use super::akita::{Base, on_large_stacks};
#[cfg(all(test, feature = "prover"))]
use super::akita::base;
use super::ring::{dot, inverse};
use super::weights::{Uses, equality, prefix_equality};
#[cfg(feature = "prover")]
use super::weights::{Equality, powers};
#[cfg(feature = "prover")]
use crate::support::commitment::{SharedCommitmentKey, key_elements};
use crate::circuit::ccs::shape::Profile;

/// A ring element's `D = 64` lanes.
pub(crate) const LANE_VARS: usize = D.trailing_zeros() as usize;
/// κ's rows, padded to `2^ROW_VARS`.
pub(crate) const ROW_VARS: usize = 5;
/// κ, the key's rows (Lean `params`' `rows`): the lane cube's, 17.
pub(crate) const KAPPA: usize = Profile::V1.kappa as usize;

/// The row-variable count `⌈log₂ κ⌉` padding `κ` rows into a power of two.
#[allow(dead_code)]
pub(crate) const fn row_vars_for(kappa: usize) -> usize {
    kappa.next_power_of_two().trailing_zeros() as usize
}
/// v1's blocks on the lane cube, `2^ℓ₁` with ℓ₁ = 19 (`vectors/lane_package/`), which every v1 run
/// has and the verifier's key must have: `VerificationKey::from_bytes` also takes the tests' pin of
/// 512.
pub(crate) const V1_BLOCKS: usize = 1 << 19;
const _: () = assert!(D == 1 << LANE_VARS && KAPPA <= 1 << ROW_VARS && 1 << (ROW_VARS - 1) < KAPPA);
/// The key elements derived together, one SHAKE128 state each (`support::commitment::key_elements`).
/// A key's blocks are a power of two, 512 or more (`Schedules::blocks`), so a batch is 8 blocks of one row.
#[cfg(feature = "prover")]
const BATCH: usize = 8;

/// The seed of the pinned keys, the one v1's vectors use (`vectors/ivc/ivc_v1.json`,
/// `vectors/lane_package/fprime_v1.json`). DR-011 leaves a deployment's seed open, and the key of
/// another seed needs a pin of its own.
pub(crate) const SEED: [u8; 32] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31];

const MAGIC: &[u8; 16] = b"PGL-COMPRESS-VK1";
pub(crate) const MAGIC_V2: &[u8; 16] = b"PGL-COMPRESS-VK2";

/// Canonical v1 verification-key byte encoding (`CompressionKey.encodeVK1`).
pub(crate) fn encode_vk1(blocks: u64, commitment: &[u8], setup_prefixes: &[u8]) -> Vec<u8> {
    let mut bytes = MAGIC.to_vec();
    bytes.extend(blocks.to_le_bytes());
    for part in [commitment, setup_prefixes] {
        bytes.extend((part.len() as u64).to_le_bytes());
        bytes.extend_from_slice(part);
    }
    bytes
}

/// Canonical v2 verification-key byte encoding (`CompressionKey.encodeVK2`), binding `blocks`,
/// `kappa`, and `setup_mode` before the commitment and setup-prefix payloads.
pub(crate) fn encode_vk2(
    blocks: u64,
    kappa: u64,
    setup_mode: AkitaSetupMode,
    commitment: &[u8],
    setup_prefixes: &[u8],
) -> Vec<u8> {
    let mut bytes = MAGIC_V2.to_vec();
    bytes.extend(blocks.to_le_bytes());
    bytes.extend(kappa.to_le_bytes());
    bytes.push(setup_mode.byte());
    for part in [commitment, setup_prefixes] {
        bytes.extend((part.len() as u64).to_le_bytes());
        bytes.extend_from_slice(part);
    }
    bytes
}

/// Decoded v2 verification-key envelope (`CompressionKey.decodeVK2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DecodedVk2 {
    pub(crate) blocks: u64,
    pub(crate) kappa: u64,
    pub(crate) setup_mode: AkitaSetupMode,
    pub(crate) commitment: Vec<u8>,
    pub(crate) setup_prefixes: Vec<u8>,
}

pub(crate) fn decode_vk2(bytes: &[u8]) -> Option<DecodedVk2> {
    let rest = bytes.strip_prefix(MAGIC_V2)?;
    let (blocks, rest) = read_u64_le(rest)?;
    let (kappa, rest) = read_u64_le(rest)?;
    let (&mode_byte, rest) = rest.split_first()?;
    let setup_mode = AkitaSetupMode::from_byte(mode_byte)?;
    let (commitment, rest) = read_sized(rest)?;
    let (setup_prefixes, rest) = read_sized(rest)?;
    if !rest.is_empty() {
        return None;
    }
    Some(DecodedVk2 {
        blocks,
        kappa,
        setup_mode,
        commitment: commitment.to_vec(),
        setup_prefixes: setup_prefixes.to_vec(),
    })
}

fn read_u64_le(input: &[u8]) -> Option<(u64, &[u8])> {
    let (head, rest) = input.split_at_checked(8)?;
    Some((u64::from_le_bytes(head.try_into().ok()?), rest))
}

fn read_sized(input: &[u8]) -> Option<(&[u8], &[u8])> {
    let (len, rest) = read_u64_le(input)?;
    let len = usize::try_from(len).ok()?;
    rest.split_at_checked(len)
}

/// The commitment to the key polynomial and the commitments of Akita's setup, as pinned.
#[derive(Clone)]
pub struct VerificationKey {
    schedules: &'static Schedules,
    commitment: Vec<u8>,
    setup_prefixes: Vec<u8>,
    /// Each row's verifier, built when a proof first needs it.
    akita: Arc<[OnceLock<Verifier>]>,
    akita_fresh: Arc<[OnceLock<Verifier>]>,
}

impl VerificationKey {
    /// The pinned key of `seed`'s Ajtai key of `blocks` blocks at v1's κ = 17 and recursive mode.
    pub fn new(seed: &[u8; 32], blocks: usize) -> Result<Self, CompressError> {
        Self::new_with_mode(seed, blocks, KAPPA, AkitaSetupMode::Recursive)
    }

    /// The pinned key of `seed`'s Ajtai key for `(blocks, kappa, mode)`.
    pub fn new_with_mode(seed: &[u8; 32], blocks: usize, kappa: usize, mode: AkitaSetupMode) -> Result<Self, CompressError> {
        if *seed != SEED {
            return Err(CompressError::Key("no key is pinned for this seed"));
        }
        Schedules::find(blocks, kappa, mode)
            .filter(|schedules| !schedules.key.is_empty())
            .map(Self::pinned)
            .ok_or(CompressError::Layout("no key is pinned for this many blocks"))
    }

    /// The pinned key that has these bytes (`VK1` for v1, `VK2` for non-v1 profiles). Other bytes
    /// are refused, whatever they decode to.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CompressError> {
        if let Some(decoded) = decode_vk2(bytes) {
            return super::akita::PROTO_V2_SCHEDULES
                .iter()
                .find(|s| {
                    s.blocks() as u64 == decoded.blocks
                        && s.kappa as u64 == decoded.kappa
                        && s.setup_mode == decoded.setup_mode
                        && !s.key.is_empty()
                        && s.key == bytes
                })
                .map(Self::pinned)
                .ok_or(CompressError::Key("the bytes are not a pinned key"));
        }
        SCHEDULES
            .iter()
            .find(|schedules| !schedules.key.is_empty() && schedules.key == bytes)
            .map(Self::pinned)
            .ok_or(CompressError::Key("the bytes are not a pinned key"))
    }

    fn pinned(schedules: &'static Schedules) -> Self {
        let header_len = if schedules.is_v1() { MAGIC.len() + 8 } else { MAGIC_V2.len() + 8 + 8 + 1 };
        let mut input = &schedules.key[header_len..];
        let mut part = || {
            let (length, rest) = input.split_at(8);
            let (part, rest) = rest.split_at(u64::from_le_bytes(length.try_into().expect("a length")) as usize);
            input = rest;
            part.to_vec()
        };
        Self::of_parts(schedules, part(), part())
    }

    fn of_parts(schedules: &'static Schedules, commitment: Vec<u8>, setup_prefixes: Vec<u8>) -> Self {
        Self {
            schedules,
            commitment,
            setup_prefixes,
            akita: schedules.rows.iter().map(|_| OnceLock::new()).collect(),
            akita_fresh: schedules.fresh_rows.iter().map(|_| OnceLock::new()).collect(),
        }
    }

    pub fn blocks(&self) -> usize {
        self.schedules.blocks()
    }

    pub fn kappa(&self) -> usize {
        self.schedules.kappa
    }

    pub fn setup_mode(&self) -> AkitaSetupMode {
        self.schedules.setup_mode
    }

    pub(crate) fn schedules(&self) -> &'static Schedules {
        self.schedules
    }

    /// The Akita commitment to the key polynomial.
    pub(crate) fn commitment(&self) -> &[u8] {
        &self.commitment
    }

    /// The verifier of the row with these polynomials.
    pub(crate) fn akita(&self, shape: Shape) -> Result<&Verifier, CompressError> {
        let row = self
            .schedules
            .rows
            .iter()
            .position(|&row| shape.key == self.schedules.key_vars && row == (shape.witness, shape.inverse))
            .ok_or(CompressError::Layout("no Akita schedule row has these polynomials"))?;
        if let Some(verifier) = self.akita[row].get() {
            return Ok(verifier);
        }
        let verifier = Verifier::new(self.schedules, shape, &self.setup_prefixes)?;
        Ok(self.akita[row].get_or_init(|| verifier))
    }

    /// The verifier of the single-group fresh row with `witness_vars` variables.
    pub(crate) fn akita_fresh(&self, witness_vars: usize) -> Result<&Verifier, CompressError> {
        let row = self
            .schedules
            .fresh_rows
            .iter()
            .position(|&vars| vars == witness_vars)
            .ok_or(CompressError::Layout("no Akita schedule row has this witness size"))?;
        if let Some(verifier) = self.akita_fresh[row].get() {
            return Ok(verifier);
        }
        let verifier = Verifier::new_fresh(self.schedules, witness_vars, self.schedules.fresh_prefixes)?;
        Ok(self.akita_fresh[row].get_or_init(|| verifier))
    }

    /// v1 keys keep their pinned `PGL-COMPRESS-VK1` bytes. Non-v1 keys serialize as
    /// `PGL-COMPRESS-VK2` with `kappa` and `setup_mode` after `blocks` (`CompressionKey.encodeVK2`).
    pub fn to_bytes(&self) -> Vec<u8> {
        if self.schedules.is_v1() {
            encode_vk1(self.blocks() as u64, &self.commitment, &self.setup_prefixes)
        } else {
            encode_vk2(self.blocks() as u64, self.kappa() as u64, self.setup_mode(), &self.commitment, &self.setup_prefixes)
        }
    }
}

impl PartialEq for VerificationKey {
    fn eq(&self, other: &Self) -> bool {
        (self.blocks(), self.kappa(), self.setup_mode(), &self.commitment, &self.setup_prefixes)
            == (other.blocks(), other.kappa(), other.setup_mode(), &other.commitment, &other.setup_prefixes)
    }
}

impl Eq for VerificationKey {}

impl fmt::Debug for VerificationKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VerificationKey")
            .field("blocks", &self.blocks())
            .field("kappa", &self.kappa())
            .field("setup_mode", &self.setup_mode())
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "prover")]
pub(crate) struct ExpandedKey {
    pub(crate) committed: Committed,
    row_source: Option<akita_pcs::DensePoly<Base>>,
}

/// Akita's prover with the Ajtai key polynomial committed eagerly or on its first general opening.
#[cfg(feature = "prover")]
pub struct ProverKey {
    pub(crate) akita: Prover,
    expanded: OnceLock<Result<ExpandedKey, CompressError>>,
    folded_buffer: std::sync::Mutex<Vec<[u64;2]>>,
    shared: SharedCommitmentKey,
    fresh_g_pool: std::sync::Mutex<Vec<Vec<E>>>,
    fresh_pair_pool: std::sync::Mutex<Vec<Vec<[E; 2]>>>,
    seed: [u8; 32],
    verification: VerificationKey,
    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    metal_sumcheck: Option<pgl_metal::ProductSumcheck>,
}

#[cfg(feature = "prover")]
impl ProverKey {
    /// Commits `seed`'s Ajtai key of `blocks` blocks at v1's κ = 17 and recursive mode.
    pub fn new(seed: &[u8; 32], blocks: usize) -> Result<Self, CompressError> {
        Self::new_with_shared_key(seed, blocks).map(|(key, _)| key)
    }

    /// Commits `seed`'s Ajtai key for `(blocks, kappa, mode)`.
    pub fn new_with_mode(seed: &[u8; 32], blocks: usize, kappa: usize, mode: AkitaSetupMode) -> Result<Self, CompressError> {
        Self::new_with_shared_key_and_mode(seed, blocks, kappa, mode).map(|(key, _)| key)
    }

    /// Commit the DR-011 polynomial and share its canonical words with lane prover setups.
    pub fn new_with_shared_key(seed: &[u8; 32], blocks: usize) -> Result<(Self, SharedCommitmentKey), CompressError> {
        Self::new_with_shared_key_and_mode(seed, blocks, KAPPA, AkitaSetupMode::Recursive)
    }

    /// Commit the DR-011 polynomial for `(blocks, kappa, mode)` and share its canonical words.
    pub fn new_with_shared_key_and_mode(
        seed: &[u8; 32],
        blocks: usize,
        kappa: usize,
        mode: AkitaSetupMode,
    ) -> Result<(Self, SharedCommitmentKey), CompressError> {
        let schedules = Schedules::find(blocks, kappa, mode).ok_or(CompressError::Layout(
            "no Akita schedule has a key of this many blocks",
        ))?;
        let words = Arc::new(key_words_for_kappa(seed, blocks, kappa));
        let akita = Prover::new(schedules)?;
        let (committed, row_source) = akita.commit_key_words(schedules.first(), Arc::clone(&words))?;
        let verification = VerificationKey::of_parts(schedules, committed.bytes.clone(), akita.setup_prefixes(schedules)?);
        let shared = SharedCommitmentKey::new(*seed, blocks, words);
        let expanded = OnceLock::from(Ok(ExpandedKey { committed, row_source }));
        let key = Self::from_parts(*seed, akita, verification, shared.clone(), expanded);
        Ok((key, shared))
    }

    /// A pinned key with its Ajtai polynomial expanded and committed on the first general opening.
    /// Direct-fresh proofs use only the pinned verification-key bytes and the Akita setup.
    /// Returns an error for an unpinned seed or size, or if the general-opening Akita setup prefixes differ from their pin.
    pub fn deferred_pinned(seed: &[u8; 32], blocks: usize) -> Result<(Self, SharedCommitmentKey), CompressError> {
        Self::deferred_pinned_with_mode(seed, blocks, KAPPA, AkitaSetupMode::Recursive)
    }

    /// A pinned key for `(blocks, kappa, mode)` with its Ajtai polynomial expanded on first general opening.
    pub fn deferred_pinned_with_mode(
        seed: &[u8; 32],
        blocks: usize,
        kappa: usize,
        mode: AkitaSetupMode,
    ) -> Result<(Self, SharedCommitmentKey), CompressError> {
        let verification = VerificationKey::new_with_mode(seed, blocks, kappa, mode)?;
        let akita = Prover::new(verification.schedules)?;
        if akita.setup_prefixes(verification.schedules)? != verification.setup_prefixes {
            return Err(CompressError::Key("the Akita setup differs from the pinned verification key"));
        }
        let shared = SharedCommitmentKey::deferred_with_kappa(*seed, blocks, kappa);
        Ok((Self::from_parts(*seed, akita, verification, shared.clone(), OnceLock::new()), shared))
    }

    fn from_parts(seed: [u8; 32], akita: Prover, verification: VerificationKey, shared: SharedCommitmentKey, expanded: OnceLock<Result<ExpandedKey, CompressError>>) -> Self {
        Self {
            akita, verification, shared, expanded, seed,
            folded_buffer: Default::default(),
            fresh_g_pool: Default::default(),
            fresh_pair_pool: Default::default(),
            #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
            metal_sumcheck: None,
        }
    }

    /// Require Metal for compression's supported sum-check kernels on Apple Silicon. An
    /// initialization or GPU execution failure returns an error. The CPU handles the other phases.
    pub fn require_metal(&mut self) -> Result<(), CompressError> {
        #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
        {
            if self.metal_sumcheck.is_none() {
                self.metal_sumcheck = Some(pgl_metal::ProductSumcheck::new().map_err(CompressError::Metal)?);
                self.akita.disable_metal_probes();
            }
            Ok(())
        }
        #[cfg(not(all(feature = "metal", target_os = "macos", target_arch = "aarch64")))]
        Err(CompressError::Metal("Metal compression requires Apple Silicon macOS and the metal feature".into()))
    }

    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn metal_sumcheck(&self) -> Option<&pgl_metal::ProductSumcheck> {
        self.metal_sumcheck.as_ref()
    }

    pub(crate) fn requires_metal(&self) -> bool {
        #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
        return self.metal_sumcheck.is_some();
        #[cfg(not(all(feature = "metal", target_os = "macos", target_arch = "aarch64")))]
        false
    }

    pub(crate) fn expanded(&self) -> Result<&ExpandedKey, CompressError> {
        self.expanded.get_or_init(|| {
            let (committed, row_source) = self.akita.commit_key_words(self.verification.schedules.first(), Arc::clone(self.shared.words()))?;
            if committed.bytes != self.verification.commitment {
                return Err(CompressError::Key("the Ajtai polynomial differs from the pinned verification key"));
            }
            Ok(ExpandedKey { committed, row_source })
        }).as_ref().map_err(Clone::clone)
    }

    pub(crate) fn take_fresh_g_pool(&self) -> Vec<Vec<E>> {
        core::mem::take(&mut *self.fresh_g_pool.lock().expect("fresh g pool lock"))
    }

    pub(crate) fn return_fresh_g_pool(&self, bufs: Vec<Vec<E>>) {
        let mut pool = self.fresh_g_pool.lock().expect("fresh g pool lock");
        pool.extend(bufs);
    }

    pub(crate) fn take_fresh_pair_pool(&self) -> Vec<Vec<[E; 2]>> {
        core::mem::take(&mut *self.fresh_pair_pool.lock().expect("fresh pair pool lock"))
    }

    pub(crate) fn return_fresh_pair_pool(&self, bufs: Vec<Vec<[E; 2]>>) {
        let mut pool = self.fresh_pair_pool.lock().expect("fresh pair pool lock");
        pool.extend(bufs);
    }

    pub fn verification_key(&self) -> &VerificationKey {
        &self.verification
    }

    pub(crate) fn seed(&self) -> &[u8; 32] {
        &self.seed
    }

    pub(crate) fn fold_for_proof(&self, omega: E) -> Result<FoldedRows<'_>, CompressError> {
        if !self.requires_metal()
            && std::env::var_os("PGL_METAL_KEY_FOLD").as_deref() == Some(std::ffi::OsStr::new("1"))
            && std::env::var_os("PGL_REUSE_FOLD_BUFFER").is_some()
            && let Some(poly) = &self.expanded()?.row_source
        {
            let clock = std::time::Instant::now();
            let width = self.verification.blocks() * D;
            let weights: Vec<_> = powers(omega, self.verification.kappa()).into_iter().map(coordinates).collect();
            let mut data = core::mem::take(&mut *self.folded_buffer.lock().unwrap_or_else(|e| e.into_inner()));
            let reused = data.len() == width;
            if !reused {
                data = vec![[0; 2]; width];
            }
            if poly.metal_weighted_rows_into(&weights, &mut data) {
                std::eprintln!("PUBLIC_KEY_FOLD backend=metal_workspace reused={reused} cells={width} us={}", clock.elapsed().as_micros());
                return Ok(FoldedRows { data, slot: Some(&self.folded_buffer) });
            }
        }
        Ok(FoldedRows { data: self.fold(omega)?, slot: None })
    }

    /// `F = Σ_{i < κ} ω^i A_i` on the shared public key's cells `h + 64 j` (Lean `folded`).
    pub(crate) fn fold(&self, omega: E) -> Result<Vec<[u64; 2]>, CompressError> {
        let start = std::time::Instant::now();
        let powers = powers(omega, self.verification.kappa());
        if !self.requires_metal()
            && std::env::var_os("PGL_METAL_KEY_FOLD").as_deref() == Some(std::ffi::OsStr::new("1"))
            && let Some(poly) = &self.expanded()?.row_source
        {
            let weights: Vec<_> = powers.iter().map(|p| [p.re.get(), p.im.get()]).collect();
            if let Some(words) = poly.metal_weighted_rows(&weights) {
                if std::env::var_os("PGL_KEY_FOLD_TIMES").is_some() { std::eprintln!("PUBLIC_KEY_FOLD backend=metal cells={} us={}", words.len(),start.elapsed().as_micros()); }
                return Ok(words);
            }
        }
        let width = self.verification.blocks() * D;
        let words = self.shared.words();
        let folded = fold_rows(words, width, &powers);
        if std::env::var_os("PGL_KEY_FOLD_TIMES").is_some() {
            std::eprintln!("PUBLIC_KEY_FOLD backend=cpu cells={} us={}", folded.len(), start.elapsed().as_micros());
        }
        Ok(folded)
    }
}

#[cfg(feature = "prover")]
pub(crate) fn fold_rows(words: &[u64], width: usize, weights: &[E]) -> Vec<[u64; 2]> {
    if width == 0 || weights.is_empty() {
        return vec![[0; 2]; width];
    }
    assert!(
        words.len() >= weights.len() * width,
        "folded rows require {} words, got {}",
        weights.len() * width,
        words.len()
    );
    const TILE: usize = 256;
    let unit_first = weights[0] == E::ONE;
    let full_tiles = width / TILE;
    let mut folded: Vec<[u64; 2]> = (0..full_tiles)
        .into_par_iter()
        .map(|tile| {
            let offset = tile * TILE;
            let (mut re_lo, mut im_lo, start_row) = if unit_first {
                let row0 = &words[offset..offset + TILE];
                (core::array::from_fn::<u128, TILE, _>(|lane| u128::from(row0[lane])), [0u128; TILE], 1)
            } else {
                ([0u128; TILE], [0u128; TILE], 0)
            };
            let mut re_wraps = [0u32; TILE];
            let mut im_wraps = [0u32; TILE];
            for (row, weight) in weights.iter().enumerate().skip(start_row) {
                let wre = u128::from(weight.re.get());
                let wim = u128::from(weight.im.get());
                let src = &words[row * width + offset..row * width + offset + TILE];
                for lane in 0..TILE {
                    let x = u128::from(src[lane]);
                    let (r, rc) = re_lo[lane].overflowing_add(x * wre);
                    let (s, ic) = im_lo[lane].overflowing_add(x * wim);
                    re_lo[lane] = r;
                    im_lo[lane] = s;
                    re_wraps[lane] += u32::from(rc);
                    im_wraps[lane] += u32::from(ic);
                }
            }
            core::array::from_fn(|lane| {
                [
                    Fq::from_u160(re_lo[lane], re_wraps[lane]).get(),
                    Fq::from_u160(im_lo[lane], im_wraps[lane]).get(),
                ]
            })
        })
        .collect::<Vec<[[u64; 2]; TILE]>>()
        .into_flattened();
    let tail_offset = full_tiles * TILE;
    let tail = width - tail_offset;
    if tail > 0 {
        let mut re_lo = vec![0u128; tail];
        let mut im_lo = vec![0u128; tail];
        let mut re_wraps = vec![0u32; tail];
        let mut im_wraps = vec![0u32; tail];
        let start_row = if unit_first {
            for (dst, &w) in re_lo.iter_mut().zip(&words[tail_offset..width]) {
                *dst = u128::from(w);
            }
            1
        } else {
            0
        };
        for (row, weight) in weights.iter().enumerate().skip(start_row) {
            let wre = u128::from(weight.re.get());
            let wim = u128::from(weight.im.get());
            let src = &words[row * width + tail_offset..row * width + width];
            for lane in 0..tail {
                let x = u128::from(src[lane]);
                let (r, rc) = re_lo[lane].overflowing_add(x * wre);
                let (s, ic) = im_lo[lane].overflowing_add(x * wim);
                re_lo[lane] = r;
                im_lo[lane] = s;
                re_wraps[lane] += u32::from(rc);
                im_wraps[lane] += u32::from(ic);
            }
        }
        folded.reserve(tail);
        for lane in 0..tail {
            folded.push([
                Fq::from_u160(re_lo[lane], re_wraps[lane]).get(),
                Fq::from_u160(im_lo[lane], im_wraps[lane]).get(),
            ]);
        }
    }
    folded
}

/// The CPU and Metal key folds both produce the two canonical coordinates in this order.
#[cfg(feature = "prover")]
pub(crate) fn coordinates(value: E) -> [u64; 2] {
    [value.re.get(), value.im.get()]
}

#[cfg(feature = "prover")]
pub(crate) fn extension([re, im]: [u64; 2]) -> E {
    E { re: Fq::reduce(re), im: Fq::reduce(im) }
}

/// The key polynomial's cells before its padding rows, `κ · blocks · D` of them, [`BATCH`] blocks at a time.
#[cfg(all(test, feature = "prover"))]
pub(crate) fn key_cells(seed: &[u8; 32], blocks: usize) -> Vec<Base> {
    key_coefficients(seed, blocks, KAPPA, base)
}

#[cfg(feature = "prover")]
#[allow(dead_code)]
pub(crate) fn key_words(seed: &[u8; 32], blocks: usize) -> Vec<u64> {
    key_words_for_kappa(seed, blocks, KAPPA)
}

#[cfg(feature = "prover")]
pub(crate) fn key_words_for_kappa(seed: &[u8; 32], blocks: usize, kappa: usize) -> Vec<u64> {
    key_coefficients(seed, blocks, kappa, Fq::get)
}

#[cfg(feature = "prover")]
fn key_coefficients<T: Clone + Send + Sync>(
    seed: &[u8; 32],
    blocks: usize,
    kappa: usize,
    encode: impl Fn(Fq) -> T + Send + Sync,
) -> Vec<T> {
    assert!(blocks.is_multiple_of(BATCH), "key blocks must be a multiple of {BATCH}");
    let mut cells = vec![encode(Fq::ZERO); kappa * blocks * D];
    on_large_stacks(|| {
        cells.par_chunks_mut(BATCH * D).enumerate().for_each(|(chunk, lanes)| {
            let (row, block) = ((BATCH * chunk / blocks) as u32, BATCH * chunk % blocks);
            let mut elements = [Rq::ZERO; BATCH];
            key_elements(seed, row, core::array::from_fn(|k| (block + k) as u64), &mut elements);
            for (cell, &coefficient) in lanes.iter_mut().zip(elements.iter().flat_map(Rq::coeffs)) {
                *cell = encode(coefficient);
            }
        })
    });
    cells
}

/// The point of the key polynomial's `row_vars` row variables at which its rows weigh `ω^i / scale`,
/// and the scale (Lean `rowPoint`, `rowScale`). `1 + ω^{2^k} = 0` gives no point and no proof.
pub(crate) fn row_point_for(omega: E, row_vars: usize) -> Result<(Vec<E>, E), CompressError> {
    let mut point = Vec::with_capacity(row_vars);
    let (mut scale, mut power) = (E::ONE, omega);
    for _ in 0..row_vars {
        let sum = E::ONE + power;
        point.push(power * inverse(sum).ok_or(CompressError::Challenge)?);
        scale *= sum;
        power = power * power;
    }
    Ok((point, scale))
}

#[cfg(test)]
pub(crate) fn row_point(omega: E) -> Result<([E; ROW_VARS], E), CompressError> {
    let (point, scale) = row_point_for(omega, ROW_VARS)?;
    Ok((point.try_into().expect("ROW_VARS coordinates"), scale))
}

/// The key sum-check's weights `T` on the key's cells `h + 64 j` (Lean `weightTable`): lane `h`'s
/// form times `Σ_c coefficient_c eq(β_c, j)`.
#[cfg(feature = "prover")]
pub(crate) fn block_weights(uses: &Uses<'_>) -> Vec<E> {
    let blocks = uses.claims.iter().map(|claim| claim.blocks).max().unwrap_or(0);
    let mut by_block = vec![E::ZERO; blocks];
    for claim in uses.key_groups() {
        let weights = Equality::new(claim.point).scaled(claim.coefficient);
        by_block[..claim.blocks].par_iter_mut().enumerate().for_each(|(block, sum)| *sum += weights.at(block));
    }
    by_block
}

#[cfg(all(feature = "prover", test))]
pub(crate) fn weight_table(uses: &Uses<'_>) -> Vec<E> {
    block_weights(uses).into_iter().flat_map(|block| uses.form.map(|form| form * block)).collect()
}

/// `T` at a point of the lanes' and the blocks' variables (Lean `weightAt`).
pub(crate) fn weight_at(uses: &Uses<'_>, point: &[E]) -> E {
    let (lanes, blocks) = point.split_at(LANE_VARS);
    let by_block = uses.claims.iter().fold(E::ZERO, |sum, claim| sum + claim.coefficient * prefix_equality(claim.point, claim.blocks, blocks));
    dot(&equality(lanes, D), &uses.form) * by_block
}

#[cfg(feature = "prover")]
pub(crate) struct FoldedRows<'a> {
    data: Vec<[u64; 2]>,
    slot: Option<&'a std::sync::Mutex<Vec<[u64; 2]>>>,
}
#[cfg(feature = "prover")]
impl core::ops::Deref for FoldedRows<'_> {
    type Target = [[u64; 2]];
    fn deref(&self) -> &Self::Target {
        &self.data
    }
}
#[cfg(feature = "prover")]
impl AsRef<[[u64; 2]]> for FoldedRows<'_> {
    fn as_ref(&self) -> &[[u64; 2]] {
        &self.data
    }
}
#[cfg(feature = "prover")]
impl Drop for FoldedRows<'_> {
    fn drop(&mut self) {
        if let Some(slot) = self.slot {
            let mut buffer = slot.lock().unwrap_or_else(|e| e.into_inner());
            if buffer.is_empty() {
                *buffer = core::mem::take(&mut self.data);
            }
        }
    }
}
