//! # The argument's transcript: one schedule on DR-008's sponge (DR-028, section 1; DR-018, item 2)
//!
//! SuperNeo's order (`crates/ns-compress/src/{lib,prover,verifier}.rs` at `b4e170d`) on this
//! project's Poseidon2 duplex, as a chain of phases that the prover and the verifier walk, each
//! consuming the one before it, so no walk can change the order:
//!
//! ```text
//! start ──► Witness ──► Fresh ──────────────► Named ──► Inverse ──► Main ──────► Key ─────────► session
//!   statement   W │       each run: α, γ, rounds   values │ τ    V │ challenges   rounds │ ρ, values │ column   rounds │ ζ, value
//! ```
//!
//! | Op | Label | Count (field elements) |
//! |---|---|---|
//! | absorb | `compress/key` | the words of the verification key's bytes |
//! | absorb, each run | `compress/run` | its words (`claim::run_words`) |
//! | absorb | `compress/W` | the words of `W`'s commitment |
//! | squeeze E, each fresh run | `compress/alpha`, `compress/gamma` | its point's `ℓ₀ + ℓ₁`, 1 |
//! | each fresh round, absorb, squeeze E | `compress/fresh_round`, `compress/fresh_rho` | `2 (kh + 1)`, 1 |
//! | absorb, each claim | `compress/claim` | `128 (1 + s)`, its named values |
//! | squeeze F | `compress/tau` | `L = 4` |
//! | absorb | `compress/V` | the words of `V`'s commitment |
//! | squeeze E | `compress/omega`, `compress/delta`, `compress/mu`, `compress/psi`, `compress/xi`, `compress/lambda`, `compress/beta` | 1, 1, 1, `L`, `n`, `n`, the span's variables |
//! | each round, absorb, squeeze E | `compress/round`, `compress/rho` | 8, 1 |
//! | absorb ×3, squeeze E | `compress/value`, `compress/inverses`, `compress/key_part`; `compress/column` | 2, 8, 2; 2 |
//! | each key round, absorb, squeeze E | `compress/key_round`, `compress/zeta` | 6, 1 |
//! | absorb, squeeze F | `compress/key_value`; `compress/session` | 2; 4 |
//!
//! Every run's statement is absorbed before the first challenge (DR-018, item 2), and `W`'s
//! commitment before each fresh sum-check's (DR-033, item 6), so a fresh witness is fixed before
//! its norm check draws. A run's words are its key's `pgl/pp`, its steps, blocks and matrices, its
//! `U_n`'s words in the digest's order after two steps or more, its last fresh instance's commitment
//! and its public state (`claim::run_words`). A claim's named values, `Eval_K` and each `Eval_A`,
//! are absorbed after the fresh sum-checks, before `τ`. Bytes
//! are absorbed as their length, then 7 bytes to a word (SuperNeo's `byte_words`). Akita's
//! session is [`SESSION`] then the 4 words of `compress/session`, and Akita draws its own
//! challenges in it.
//!
//! The tag binds the pattern, which [`tag`] records by walking the same chain under `Record`, so
//! every count comes from the layout and the Akita row: a commitment's length is the one its
//! profile fixes (`akita::commitment_len`), and the verifier refuses a proof whose commitments have
//! another before it starts. `Hash` checks every absorb against its count.

use alloc::vec;
use alloc::vec::Vec;

use pgl_arith::{E, Fq};
use pgl_hash::pattern::tag as tag_of;
use pgl_hash::{Hash, Record, Role, Tag};

use super::CompressError;
use super::layout::{LOOKUP_VARS, LOOKUPS};
use super::weights::Challenges;

pub(crate) const DOMAIN: &str = "ProtogaLattice/v1/compress/poseidon2";
/// The label before the session words in Akita's session.
pub(crate) const SESSION: &[u8] = b"ProtogaLattice/v1/compress/akita";
const SESSION_WORDS: usize = 4;

/// One fresh sum-check's counts: its point's coordinates and its rounds' coefficients.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FreshCounts {
    pub(crate) rounds: usize,
    pub(crate) coefficients: usize,
}

/// The counts that the layout and the Akita row fix, besides the statement's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Counts {
    /// The bytes of `W`'s commitment and of `V`'s.
    pub(crate) commitments: [usize; 2],
    /// Each fresh sum-check's counts, in the runs' order.
    pub(crate) fresh: Vec<FreshCounts>,
    /// Each claim's named values' words, in the claims' order; one `ξ` and one `λ` a claim.
    pub(crate) named: Vec<usize>,
    /// The variables of the span of the witnesses with a table, `β`'s length.
    pub(crate) span: usize,
    pub(crate) rounds: usize,
    pub(crate) key_rounds: usize,
}

impl Counts {
    pub(crate) fn words(&self) -> Vec<u64> {
        let [witness, inverse] = self.commitments;
        let mut words = vec![self.named.len(), witness, inverse, self.fresh.len(), self.span, self.rounds, self.key_rounds];
        words.extend(self.fresh.iter().flat_map(|fresh| [fresh.rounds, fresh.coefficients]));
        words.extend(&self.named);
        words.into_iter().map(|count| count as u64).collect()
    }
}

/// What both sides hold before a proof: the verification key's bytes and each run's words.
pub(crate) struct Statement<'a> {
    pub(crate) key: &'a [u8],
    pub(crate) runs: &'a [Vec<Fq>],
}

/// `bytes` as words: the length, then 7 bytes to a word, little-endian.
pub(crate) fn byte_words(bytes: &[u8]) -> Vec<Fq> {
    let mut words = alloc::vec![Fq::reduce(bytes.len() as u64)];
    words.extend(bytes.chunks(7).map(|chunk| {
        let mut word = [0u8; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        Fq::reduce(u64::from_le_bytes(word))
    }));
    words
}

fn byte_word_count(bytes: usize) -> usize {
    1 + bytes.div_ceil(7)
}

/// The tag of the transcript of `statement` with these counts: the chain walked under `Record`.
pub(crate) fn tag(statement: &Statement<'_>, counts: &Counts) -> Tag {
    let mut record = Record::new();
    let mut fresh = start(&mut record, statement, counts.clone()).witness(&[]);
    for each in &counts.fresh {
        fresh.start(each.rounds);
        let zero = vec![E::ZERO; each.coefficients];
        for _ in 0..each.rounds {
            fresh.round(&zero);
        }
    }
    let named: Vec<Vec<Fq>> = counts.named.iter().map(|&words| vec![Fq::ZERO; words]).collect();
    let (_, inverse) = fresh.named(&named);
    let (_, mut main) = inverse.inverse(&[]);
    for _ in 0..counts.rounds {
        main.round(&[E::ZERO; 4]);
    }
    let (_, mut key) = main.values(E::ZERO, &[E::ZERO; LOOKUPS], E::ZERO);
    for _ in 0..counts.key_rounds {
        key.round(&[E::ZERO; 3]);
    }
    let _ = key.value(E::ZERO);
    tag_of(DOMAIN, &counts.words(), record.pattern())
}

/// The sponge of `statement`'s transcript, under its tag.
pub(crate) fn sponge(statement: &Statement<'_>, counts: &Counts) -> Hash {
    Hash::new(tag(statement, counts))
}

/// Absorb the statement. Returns the phase that absorbs `W`'s commitment.
pub(crate) fn start<'r, R: Role>(role: &'r mut R, statement: &Statement<'_>, counts: Counts) -> Witness<'r, R> {
    let key = byte_words(statement.key);
    role.absorb::<Fq>("compress/key", key.len(), &[&key]);
    for run in statement.runs {
        role.absorb::<Fq>("compress/run", run.len(), &[run]);
    }
    Witness { role, counts }
}

pub(crate) struct Witness<'r, R> {
    role: &'r mut R,
    counts: Counts,
}

impl<'r, R: Role> Witness<'r, R> {
    /// Absorb `W`'s commitment. Returns the phase of the fresh sum-checks.
    pub(crate) fn witness(self, commitment: &[u8]) -> Fresh<'r, R> {
        let count = byte_word_count(self.counts.commitments[0]);
        self.role.absorb_words("compress/W", count, byte_words(commitment).into_iter());
        Fresh { role: self.role, counts: self.counts }
    }
}

/// The fresh sum-checks, one a run: draw `α` and `γ`, then each round's coefficients and challenge.
pub(crate) struct Fresh<'r, R> {
    role: &'r mut R,
    counts: Counts,
}

impl<'r, R: Role> Fresh<'r, R> {
    /// A fresh sum-check's `α ∈ E^{variables}` and `γ ∈ E`.
    pub(crate) fn start(&mut self, variables: usize) -> (Vec<E>, E) {
        let alpha = self.role.squeeze::<E>("compress/alpha", variables);
        let gamma = self.role.squeeze_one::<E>("compress/gamma");
        (alpha, gamma)
    }

    /// Absorb one round's coefficients, then draw its challenge.
    pub(crate) fn round(&mut self, coefficients: &[E]) -> E {
        self.role.absorb::<E>("compress/fresh_round", coefficients.len(), &[coefficients]);
        self.role.squeeze_one::<E>("compress/fresh_rho")
    }

    /// After every fresh sum-check, absorb each claim's named values, then draw `τ ∈ F^L`.
    pub(crate) fn named(self, named: &[Vec<Fq>]) -> ([Fq; LOOKUPS], Inverse<'r, R>) {
        for words in named {
            self.role.absorb::<Fq>("compress/claim", words.len(), &[words]);
        }
        let drawn = self.role.squeeze::<Fq>("compress/tau", LOOKUPS);
        let taus = core::array::from_fn(|k| drawn[k]);
        (taus, Inverse { role: self.role, counts: self.counts, taus })
    }
}

pub(crate) struct Inverse<'r, R> {
    role: &'r mut R,
    counts: Counts,
    taus: [Fq; LOOKUPS],
}

impl<'r, R: Role> Inverse<'r, R> {
    /// Absorb `V`'s commitment, then draw the challenges of the weights and the lookups.
    pub(crate) fn inverse(self, commitment: &[u8]) -> (Challenges, Main<'r, R>) {
        let count = byte_word_count(self.counts.commitments[1]);
        self.role.absorb_words("compress/V", count, byte_words(commitment).into_iter());
        let mut one = |label| self.role.squeeze_one::<E>(label);
        let (omega, delta, mu) = (one("compress/omega"), one("compress/delta"), one("compress/mu"));
        let psi = self.role.squeeze::<E>("compress/psi", LOOKUPS);
        let xi = self.role.squeeze::<E>("compress/xi", self.counts.named.len());
        let lambda = self.role.squeeze::<E>("compress/lambda", self.counts.named.len());
        let beta = self.role.squeeze::<E>("compress/beta", self.counts.span);
        let challenges = Challenges { taus: self.taus, omega, delta, mu, psi: core::array::from_fn(|k| psi[k]), xi, lambda, beta };
        (challenges, Main { role: self.role, counts: self.counts, done: 0 })
    }
}

/// A sum-check's rounds: absorb a round, draw its challenge.
pub(crate) trait Rounds<const COEFFICIENTS: usize> {
    fn round(&mut self, coefficients: &[E; COEFFICIENTS]) -> E;
}

pub(crate) struct Main<'r, R> {
    role: &'r mut R,
    counts: Counts,
    done: usize,
}

impl<R: Role> Rounds<4> for Main<'_, R> {
    fn round(&mut self, coefficients: &[E; 4]) -> E {
        self.done += 1;
        self.role.absorb::<E>("compress/round", 4, &[coefficients]);
        self.role.squeeze_one::<E>("compress/rho")
    }
}

impl<'r, R: Role> Main<'r, R> {
    /// After every round, absorb `W(ρ)`, the values of `V`'s columns and the key part, then draw
    /// the column point.
    pub(crate) fn values(self, witness: E, inverses: &[E; LOOKUPS], key_part: E) -> ([E; LOOKUP_VARS], Key<'r, R>) {
        debug_assert_eq!(self.done, self.counts.rounds, "every round of the first sum-check");
        self.role.absorb::<E>("compress/value", 1, &[&[witness]]);
        self.role.absorb::<E>("compress/inverses", LOOKUPS, &[inverses]);
        self.role.absorb::<E>("compress/key_part", 1, &[&[key_part]]);
        let column = self.role.squeeze::<E>("compress/column", LOOKUP_VARS);
        (core::array::from_fn(|bit| column[bit]), Key { role: self.role, counts: self.counts, done: 0 })
    }
}

pub(crate) struct Key<'r, R> {
    role: &'r mut R,
    counts: Counts,
    done: usize,
}

impl<R: Role> Rounds<3> for Key<'_, R> {
    fn round(&mut self, coefficients: &[E; 3]) -> E {
        self.done += 1;
        self.role.absorb::<E>("compress/key_round", 3, &[coefficients]);
        self.role.squeeze_one::<E>("compress/zeta")
    }
}

impl<R: Role> Key<'_, R> {
    /// After every key round, absorb the key polynomial's value, then draw Akita's session.
    pub(crate) fn value(self, value: E) -> Vec<u8> {
        debug_assert_eq!(self.done, self.counts.key_rounds, "every round of the key sum-check");
        self.role.absorb::<E>("compress/key_value", 1, &[&[value]]);
        let words = self.role.squeeze::<Fq>("compress/session", SESSION_WORDS);
        let mut session = SESSION.to_vec();
        session.extend(words.iter().flat_map(|word| word.get().to_le_bytes()));
        session
    }
}

/// The sponge's verdict on every count: a mismatch is a bug of the caller, since the verifier
/// checks the proof's lengths first.
pub(crate) fn finish(hash: Hash) -> Result<(), CompressError> {
    hash.finish().map(|_| ()).map_err(|_| CompressError::Rejected("a transcript operation has another count than its schedule"))
}

pub(crate) mod fresh_only {
    use super::*;
    use crate::support::wire::Kind;

    pub(crate) const DOMAIN: &str = "ProtogaLattice/v1/compress/fresh/poseidon2";

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Counts {
        /// The wire kind absorbed after the statement (`super::super::fresh_only_wire_kind`).
        pub(crate) wire_kind: Option<Kind>,
        pub(crate) witness_commitment: usize,
        pub(crate) fresh: Vec<FreshCounts>,
        pub(crate) named: Vec<usize>,
        pub(crate) rounds: usize,
    }

    impl Counts {
        pub(crate) fn words(&self) -> Vec<u64> {
            let mut words = vec![self.named.len(), self.witness_commitment, self.fresh.len(), self.rounds];
            words.extend(self.fresh.iter().flat_map(|fresh| [fresh.rounds, fresh.coefficients]));
            words.extend(&self.named);
            words.into_iter().map(|count| count as u64).collect()
        }
    }

    pub(crate) fn tag(statement: &Statement<'_>, counts: &Counts) -> Tag {
        let mut record = Record::new();
        let mut fresh = start(&mut record, statement, counts.clone()).witness(&[]);
        for each in &counts.fresh {
            fresh.start(each.rounds);
            let zero = vec![E::ZERO; each.coefficients];
            for _ in 0..each.rounds {
                fresh.round(&zero);
            }
        }
        let named: Vec<Vec<Fq>> = counts.named.iter().map(|&words| vec![Fq::ZERO; words]).collect();
        let (_, _, mut main) = fresh.named(&named);
        for _ in 0..counts.rounds {
            main.round(&[E::ZERO; 3]);
        }
        let _ = main.value(E::ZERO);
        tag_of(DOMAIN, &counts.words(), record.pattern())
    }

    pub(crate) fn sponge(statement: &Statement<'_>, counts: &Counts) -> Hash {
        Hash::new(tag(statement, counts))
    }

    pub(crate) fn start<'r, R: Role>(role: &'r mut R, statement: &Statement<'_>, counts: Counts) -> Witness<'r, R> {
        let key = byte_words(statement.key);
        role.absorb::<Fq>("compress/key", key.len(), &[&key]);
        for run in statement.runs {
            role.absorb::<Fq>("compress/run", run.len(), &[run]);
        }
        if let Some(kind) = counts.wire_kind {
            role.absorb::<Fq>("compress/wire_kind", 1, &[&[Fq::reduce(kind as u64)]]);
        }
        Witness { role, counts }
    }

    pub(crate) struct Witness<'r, R> {
        role: &'r mut R,
        counts: Counts,
    }

    impl<'r, R: Role> Witness<'r, R> {
        pub(crate) fn witness(self, commitment: &[u8]) -> Fresh<'r, R> {
            let count = byte_word_count(self.counts.witness_commitment);
            self.role.absorb_words("compress/W", count, byte_words(commitment).into_iter());
            Fresh { role: self.role, counts: self.counts }
        }
    }

    pub(crate) struct Fresh<'r, R> {
        role: &'r mut R,
        counts: Counts,
    }

    impl<'r, R: Role> Fresh<'r, R> {
        pub(crate) fn start(&mut self, variables: usize) -> (Vec<E>, E, E) {
            let alpha = self.role.squeeze::<E>("compress/alpha", variables);
            let gamma = self.role.squeeze_one::<E>("compress/gamma");
            let beta = self.role.squeeze_one::<E>("compress/fresh_beta");
            (alpha, gamma, beta)
        }

        pub(crate) fn round(&mut self, coefficients: &[E]) -> E {
            self.role.absorb::<E>("compress/fresh_round", coefficients.len(), &[coefficients]);
            self.role.squeeze_one::<E>("compress/fresh_rho")
        }

        pub(crate) fn named(self, named: &[Vec<Fq>]) -> (E, E, Main<'r, R>) {
            for words in named {
                self.role.absorb::<Fq>("compress/claim", words.len(), &[words]);
            }
            let omega = self.role.squeeze_one::<E>("compress/omega");
            let mu = self.role.squeeze_one::<E>("compress/mu");
            (omega, mu, Main { role: self.role, counts: self.counts, done: 0 })
        }
    }

    pub(crate) struct Main<'r, R> {
        role: &'r mut R,
        counts: Counts,
        done: usize,
    }

    impl<R: Role> Rounds<3> for Main<'_, R> {
        fn round(&mut self, coefficients: &[E; 3]) -> E {
            self.done += 1;
            self.role.absorb::<E>("compress/round", 3, &[coefficients]);
            self.role.squeeze_one::<E>("compress/rho")
        }
    }

    impl<R: Role> Main<'_, R> {
        pub(crate) fn value(self, witness: E) -> Vec<u8> {
            debug_assert_eq!(self.done, self.counts.rounds, "every round of the fresh-only sum-check");
            self.role.absorb::<E>("compress/value", 1, &[&[witness]]);
            let words = self.role.squeeze::<Fq>("compress/session", SESSION_WORDS);
            let mut session = SESSION.to_vec();
            session.extend(words.iter().flat_map(|word| word.get().to_le_bytes()));
            session
        }
    }
}
