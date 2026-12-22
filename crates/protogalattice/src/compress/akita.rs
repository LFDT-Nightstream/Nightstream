//! # The boundary to the Akita commitment scheme (ePrint 2026/1983; DR-028, section 3)
//!
//! Ported from SuperNeo at commit `b4e170d`, `crates/ns-compress/src/akita.rs` (Apache-2.0; see
//! `NOTICE`). The names of our types, the error and the schedules differ, and the schedule files
//! of one key size make one catalog.
//!
//! **The schedules.** A row of a schedule names three polynomials, each with one variable count.
//! The key and then `W` are precommitted, and `V` is the final group (DR-028, section 1). At v1
//! each claim's witness is `2^19` blocks of 64 lanes, `2^25` cells (DR-033, item 5). A run of two
//! steps or more has two claims, its running claim with the counts of its table `[−128 (n − 1),
//! 128 (n − 1)]` in at most `2^14` cells, and its fresh claim without a table. A run of one step
//! has its fresh claim alone (DR-033, item 6). With the witnesses with a table first, then the
//! others, then the counts, `Implementation/Folding/Lane/Computation/Compress.lean`'s `params` and the model's `WellFormed` need
//! these variable counts, and `layout.rs` takes the first row that holds them (computed):
//!
//! | runs of two steps or more | their claims | `W` | span of the witnesses with a table | `V`, the span and `L = 4` columns | row |
//! |---|---|---|---|---|---|
//! | none, one run of one step | 1 | 25 | none | 2 | `(26, 27)` |
//! | 1 | 2 | 27 | 25 | 27 | `(27, 28)` |
//! | 2 | 4 | 28 | 26 | 28 | `(28, 29)` |
//! | 3 | 6 | 28 | 27 | 29 | `(28, 29)` |
//! | 4 | 8 | 29 | 27 | 29 | `(29, 29)` |
//! | 5 to 7 | 10 to 14 | 29 | 28 | 30 | `(29, 30)` |
//! | 8 | 16 | 30 | 28 | 30 | `(30, 30)` |
//!
//! **The capacity.** A direct one-step batch packs the assignment columns into a single
//! witness and can fit up to 64 runs, subject to the packed width (`Layout::new_direct_fresh`).
//! The general rows above hold up to 32 fresh claims alone, or 31 claims including
//! at most eight running claims. For example,
//! 8 two-step runs and 15 one-step runs use all 31 claims (computed). A ninth run of two steps
//! or more needs `V = 31`, and 32 claims with a table among them `W = 31`. Lean's
//! `V1LaneFinalKnowledge` covers up to 64 runs and 128 claims, so the rows, not the proof, are the
//! limit, and [`layout::Layout::new`](super::layout::Layout::new) refuses more with
//! `CompressError::Layout`. Eight runs of two steps compress at a peak footprint of 34.3 GB
//! (measured, `compress_final_v1_eight_two_step_runs`), about what a 64 GB machine has beside a
//! 30 GB virtual machine. The planner also gave `(31, 31)`, 16 runs, which is not pinned: its `V`
//! is `2^31` cells, 17.2 GB, and Akita's setup would grow from 30 to 31 variables (computed).
//!
//! The key has `6 + 19 + 5` variables, for its lanes, its blocks and its κ = 17 rows padded to 32.
//! Akita's planner (`gen_schedule_artifacts` at Akita's revision, built in release with
//! `--features catalog-gen`) wrote each file as SuperNeo's `scripts/akita_schedules.sh` runs
//! it, with one final group and two precommitted groups:
//!
//! ```text
//! gen_schedule_artifacts <out> --final-group fp64_dense_recursive:<V>:1 \
//!   --precommitted-group fp64_dense_recursive:<key>:1 \
//!   --precommitted-group fp64_dense_recursive:<W>:1
//! ```
//!
//! | file | key | `W` | `V` |
//! |---|---|---|---|
//! | `key20.aks`, the tests' | 20 | 16 | 16 |
//! | `key30_v27.aks` | 30 | 26 | 27 |
//! | `key30_v28.aks` | 30 | 27 | 28 |
//! | `key30_v29.aks` | 30 | `28..=29` | 29 |
//! | `key30_v30.aks` | 30 | `29..=30` | 30 |
//!
//! The planner is deterministic. The files of one key size make one catalog
//! (`Schedules::catalog`), and Akita checks its rows against the policy of `Config` as it checks a
//! file's.

#[cfg(feature = "prover")]
pub(crate) mod prover;
pub(crate) mod verifier;

use alloc::string::ToString;
use alloc::vec::Vec;
use std::sync::OnceLock;

use akita_config as config;
use akita_params as params;
use akita_types as types;
use config::proof_optimized::fp64;

mod schedule;
// Test-only schedule inspection helpers are re-exported for `crate::tests::compress`.
#[cfg_attr(not(test), allow(unused_imports))]
pub(crate) use schedule::{Config, DirectConfig, commitment_len, fresh_commitment_len, fresh_profile, fresh_row, profile, row};
use akita_serialization::{AkitaDeserialize, AkitaSerialize};
use akita_types::{CommittedGroup, SetupPrefixVerifierRegistry, sample_akita_setup_seed};
use jolt_field::Ring;
use pgl_arith::{E, Fq};
use rayon::{ThreadPool, ThreadPoolBuilder};

use super::CompressError;
use super::key::{KAPPA, LANE_VARS, ROW_VARS, row_vars_for};

const KAPPA_KEY28: usize = crate::circuit::ccs::shape::Profile::V2_RADIX7_KEY28.kappa as usize;
const ROW_VARS_KEY28: usize = row_vars_for(KAPPA_KEY28);

/// Akita's `F_q`, with the modulus of [`Fq`].
pub(crate) type Base = fp64::Field;
/// Akita's `F_q[u]/(u² − 2)`, which is [`E`] with the same basis.
pub(crate) type Extension = fp64::ExtensionField;

/// Akita's outer commitment configuration: recursive (`fp64_dense_recursive`) or direct
/// (`fp64_dense`). Canonical wire bytes match `CompressionKey.SetupMode.byte` (`0` / `1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AkitaSetupMode {
    Recursive,
    Direct,
}

impl AkitaSetupMode {
    pub(crate) const fn byte(self) -> u8 {
        match self {
            Self::Recursive => 0,
            Self::Direct => 1,
        }
    }

    pub(crate) const fn from_byte(byte: u8) -> Option<Self> {
        match byte {
            0 => Some(Self::Recursive),
            1 => Some(Self::Direct),
            _ => None,
        }
    }
}

/// The schedules of one key size. Akita checks each row against the policy of `Config` when it
/// decodes a file.
pub(crate) struct Schedules {
    pub(crate) key_vars: usize,
    pub(crate) kappa: usize,
    pub(crate) row_vars: usize,
    pub(crate) setup_mode: AkitaSetupMode,
    /// `(W, V)` of each row, sorted.
    pub(crate) rows: &'static [(usize, usize)],
    pub(crate) files: &'static [&'static [u8]],
    /// Single-group `W`-only variable counts for fresh-only proofs, sorted.
    pub(crate) fresh_rows: &'static [usize],
    pub(crate) fresh_file: &'static [u8],
    pub(crate) fresh_prefixes: &'static [u8],
    /// The pinned verification key of the key of `key::SEED` (`key::VerificationKey`).
    pub(crate) key: &'static [u8],
}

pub(crate) const SCHEDULES: [Schedules; 2] = [
    Schedules {
        key_vars: 20,
        kappa: KAPPA,
        row_vars: ROW_VARS,
        setup_mode: AkitaSetupMode::Recursive,
        rows: &[(16, 16)],
        files: &[include_bytes!("../../artifacts/key20.aks")],
        fresh_rows: &[12, 13, 14, 15, 16, 17, 18, 19, 20],
        fresh_file: include_bytes!("../../artifacts/key20_fresh.aks"),
        fresh_prefixes: include_bytes!("../../artifacts/key20_fresh.prefixes"),
        key: include_bytes!("../../artifacts/key20.vk"),
    },
    Schedules {
        key_vars: 30,
        kappa: KAPPA,
        row_vars: ROW_VARS,
        setup_mode: AkitaSetupMode::Recursive,
        rows: &[(26, 27), (27, 28), (28, 29), (29, 29), (29, 30), (30, 30)],
        files: &[
            include_bytes!("../../artifacts/key30_v27.aks"),
            include_bytes!("../../artifacts/key30_v28.aks"),
            include_bytes!("../../artifacts/key30_v29.aks"),
            include_bytes!("../../artifacts/key30_v30.aks"),
        ],
        fresh_rows: &[16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30],
        fresh_file: include_bytes!("../../artifacts/key30_fresh.aks"),
        fresh_prefixes: include_bytes!("../../artifacts/key30_fresh.prefixes"),
        key: include_bytes!("../../artifacts/key30.vk"),
    },
];

pub(crate) const PROTO_V2_SCHEDULES: [Schedules; 4] = [
    Schedules {
        key_vars: 28,
        kappa: KAPPA_KEY28,
        row_vars: ROW_VARS_KEY28,
        setup_mode: AkitaSetupMode::Recursive,
        rows: &[(26, 27), (27, 28), (28, 28)],
        files: &[
            include_bytes!("../../artifacts/key28_v27.aks"),
            include_bytes!("../../artifacts/key28_v28.aks"),
        ],
        fresh_rows: &[16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28],
        fresh_file: include_bytes!("../../artifacts/key30_fresh.aks"),
        fresh_prefixes: include_bytes!("../../artifacts/key30_fresh.prefixes"),
        key: include_bytes!("../../artifacts/key28.vk"),
    },
    Schedules {
        key_vars: 28,
        kappa: KAPPA_KEY28,
        row_vars: ROW_VARS_KEY28,
        setup_mode: AkitaSetupMode::Direct,
        rows: &[(26, 27), (27, 28), (28, 28)],
        files: &[
            include_bytes!("../../artifacts/key28_direct_v27.aks"),
            include_bytes!("../../artifacts/key28_direct_v28.aks"),
        ],
        fresh_rows: &[],
        fresh_file: &[],
        fresh_prefixes: &[],
        key: include_bytes!("../../artifacts/key28_direct.vk"),
    },
    Schedules {
        key_vars: 19,
        kappa: KAPPA_KEY28,
        row_vars: ROW_VARS_KEY28,
        setup_mode: AkitaSetupMode::Recursive,
        rows: &[(16, 16)],
        files: &[include_bytes!("../../artifacts/key19.aks")],
        fresh_rows: &[12, 13, 14, 15, 16, 17, 18, 19],
        fresh_file: include_bytes!("../../artifacts/key20_fresh.aks"),
        fresh_prefixes: include_bytes!("../../artifacts/key20_fresh.prefixes"),
        key: include_bytes!("../../artifacts/key19.vk"),
    },
    Schedules {
        key_vars: 19,
        kappa: KAPPA_KEY28,
        row_vars: ROW_VARS_KEY28,
        setup_mode: AkitaSetupMode::Direct,
        rows: &[(16, 16)],
        files: &[include_bytes!("../../artifacts/key19_direct.aks")],
        fresh_rows: &[],
        fresh_file: &[],
        fresh_prefixes: &[],
        key: include_bytes!("../../artifacts/key19_direct.vk"),
    },
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Shape {
    pub(crate) key: usize,
    pub(crate) witness: usize,
    pub(crate) inverse: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Polynomial {
    Key,
    Witness,
    Inverse,
}

impl Schedules {
    /// The schedules whose key has exactly `blocks` blocks at v1's κ = 17 and recursive mode.
    pub(crate) fn of_blocks(blocks: usize) -> Option<&'static Self> {
        Self::find(blocks, KAPPA, AkitaSetupMode::Recursive)
    }

    pub(crate) fn find(blocks: usize, kappa: usize, setup_mode: AkitaSetupMode) -> Option<&'static Self> {
        SCHEDULES
            .iter()
            .chain(PROTO_V2_SCHEDULES.iter())
            .find(|schedules| schedules.blocks() == blocks && schedules.kappa == kappa && schedules.setup_mode == setup_mode)
    }

    pub(crate) fn blocks(&self) -> usize {
        1 << (self.key_vars - LANE_VARS - self.row_vars)
    }

    /// Whether these are v1's schedules: κ = 17 under Akita's recursive setup. Every other
    /// combination binds κ, the setup mode and the wire kind (`PGL-COMPRESS-VK2`).
    pub(crate) fn is_v1(&self) -> bool {
        self.kappa == KAPPA && self.setup_mode == AkitaSetupMode::Recursive
    }

    #[cfg(test)]
    pub(crate) fn catalog(&self) -> Result<config::TrustedScheduleCatalog<Config>, CompressError> {
        schedule::catalog_for::<Config>(self)
    }

    pub(crate) fn catalog_for<C: config::CommitmentConfig>(&self) -> Result<config::TrustedScheduleCatalog<C>, CompressError> {
        schedule::catalog_for::<C>(self)
    }

    #[cfg(feature = "prover")]
    pub(crate) fn first(&self) -> Shape {
        let (witness, inverse) = self.rows[0];
        Shape { key: self.key_vars, witness, inverse }
    }
}

pub(crate) fn base(value: Fq) -> Base {
    Base::from_u64(value.get())
}

pub(crate) fn extension(value: E) -> Extension {
    Extension::new(base(value.re), base(value.im))
}

pub(crate) fn failed(error: impl core::fmt::Display) -> CompressError {
    CompressError::Akita(error.to_string())
}

/// Under fat LTO, Akita's NTT loops need more than rayon's default 2 MB stack.
pub(crate) fn on_large_stacks<R: Send>(work: impl FnOnce() -> R + Send) -> R {
    static POOL: OnceLock<Option<ThreadPool>> = OnceLock::new();
    let pool = POOL.get_or_init(|| {
        let builder = ThreadPoolBuilder::new().stack_size(64 << 20);
        let workers = std::env::var("PGL_AKITA_WORKERS").ok().and_then(|n| n.parse::<usize>().ok());
        let builder = if let Some(n) = workers { builder.num_threads(n) } else { builder };
        builder.build().ok()
    });
    match pool {
        Some(pool) => pool.install(work),
        None => work(),
    }
}

fn bytes_of(value: &impl AkitaSerialize) -> Result<Vec<u8>, CompressError> {
    let mut bytes = Vec::new();
    value.serialize_compressed(&mut bytes).map_err(failed)?;
    Ok(bytes)
}

pub(crate) fn commitment_bytes(commitment: &CommittedGroup<Base>) -> Result<Vec<u8>, CompressError> {
    bytes_of(commitment)
}

pub(crate) fn commitment(bytes: &[u8]) -> Result<CommittedGroup<Base>, CompressError> {
    let commitment = CommittedGroup::<Base>::deserialize_compressed(bytes, &()).map_err(|_| CompressError::Rejected("an Akita commitment does not decode"))?;
    if commitment_bytes(&commitment)? != bytes {
        return Err(CompressError::Rejected("an Akita commitment is not canonical"));
    }
    Ok(commitment)
}

pub(crate) fn setup_prefixes(bytes: &[u8]) -> Result<SetupPrefixVerifierRegistry<Base>, CompressError> {
    let registry = SetupPrefixVerifierRegistry::<Base>::deserialize_compressed(bytes, &()).map_err(|_| CompressError::Rejected("the commitments of Akita's setup do not decode"))?;
    if bytes_of(&registry)? != bytes || *registry.setup_seed() != sample_akita_setup_seed() {
        return Err(CompressError::Rejected("the commitments of Akita's setup are not canonical"));
    }
    Ok(registry)
}
