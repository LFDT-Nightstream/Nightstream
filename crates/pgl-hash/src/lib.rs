//! # ProtogaLattice v1 hashes and transcript roles
//!
//! Mirrors `Implementation/Transcript/Hash/Keccak.lean`, `Implementation/Transcript/Hash/Poseidon2.lean`, `Spec/Transcript/FiatShamir/Transcript.lean`,
//! `Spec/Transcript/Duplex/Model.lean` (the sponge) and `Implementation/Transcript/FiatShamir/Duplex.lean`. This crate knows the sponge's
//! discipline, the frame format, and the three ways a schedule runs ([`role`]: `Record`, `Hash`,
//! `Check`). It knows no protocol: which labels a step absorbs, and in what order, is
//! `protogalattice`'s step schedule.
//!
//! Everything here reads public data but one input of SHAKE128: the tags, the transcript, the key
//! derivation and the permutation, which [`poseidon2::permute_with`] also runs on affine forms to
//! build DR-009's circuit. The prover's blinding mask is SHAKE128 of a secret seed, which the
//! sponge reads with no branch or address that depends on it ([`shake`]).
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod bounded_nonce;
pub mod duplex;
pub mod pattern;
pub mod poseidon2;
pub mod role;
pub mod sample;
pub mod shake;

pub use bounded_nonce::{BoundedNonceProfile, BoundedNonceReject};
pub use duplex::{Duplex, RATE, WIDTH};
pub use pattern::{PatternOp, SampleKind, Tag};
pub use role::{Check, CountMismatch, Hash, Record, Replay, Role};
pub use sample::{ChallengeSeed, Sample};
