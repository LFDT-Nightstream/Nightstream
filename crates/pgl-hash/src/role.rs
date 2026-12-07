//! # One schedule, three roles
//!
//! A *schedule* is a function generic over `R: Role` that performs a protocol's transcript
//! operations in order: [`Role::absorb`] public data both sides hold, [`Role::send`] a prover
//! message, [`Role::squeeze`] challenges. Every operation names its count, from the step's shape,
//! so the pattern never depends on the data passed in. `protogalattice` has three schedules: the
//! step, the accumulator digest and the pp digest. Each runs as:
//!
//! | Role | Sponge | A sent message | Used for |
//! |---|---|---|---|
//! | [`Record`] | none: records the I/O pattern and the tape length | counted, defaults returned | the tags, the proof length |
//! | [`Hash`] | DR-008's duplex | supplied, appended to the tape | the prover (its tape is the proof), every digest |
//! | [`Check`] | DR-008's duplex | read from the tape | the verifier |
//!
//! So: the tag's pattern is recorded from the code that hashes and cannot drift from it; the
//! proof's layout is the order of `send` calls and cannot drift from the transcript; prover and
//! verifier walk the same schedule; and the proof length is the recorded tape length, not a second
//! formula. Labels are the only strings, and they appear once, in the schedules.
//!
//! **Counts are checked, never trusted.** `Hash` and `Check` compare every message and absorb
//! with its named count. A mismatch never panics and never desynchronizes the tape (short messages
//! are padded, long ones cut); it is reported once, by `finish`.

use alloc::vec;
use alloc::vec::Vec;

use pgl_arith::{Fq, Wire};

use crate::duplex::Duplex;
use crate::pattern::{PatternOp, Tag};
use crate::sample::Sample;

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::Record {}
    impl Sealed for super::Hash {}
    impl Sealed for super::Check<'_> {}
}

/// One way of running a schedule. Sealed: the three roles are the whole design.
pub trait Role: sealed::Sealed {
    /// What a schedule hands to [`Role::send`]: the message under [`Hash`], nothing otherwise.
    type Msg<X>;

    /// Absorb public data as one pattern entry of `count` values of `X`. `parts` are absorbed in
    /// order with no squeeze between, which is one absorb (positions advance per element).
    fn absorb<X: Wire>(&mut self, label: &'static str, count: usize, parts: &[&[X]]);

    /// [`Role::absorb`] of the `count` field elements `words` yields, in order, for data too large
    /// to copy into one slice, such as a CCS's words. [`Record`] does not run `words`.
    fn absorb_words(&mut self, label: &'static str, count: usize, words: impl Iterator<Item = Fq>);

    /// A prover message of `count` values of `X`: absorbed as one pattern entry, and on the tape.
    /// Returns the message as sent ([`Hash`]), as read ([`Check`]) or as defaults ([`Record`]).
    fn send<X: Wire>(&mut self, label: &'static str, count: usize, msg: Self::Msg<X>) -> Vec<X>;

    /// One squeeze request of `count` samples of `X`.
    fn squeeze<X: Sample>(&mut self, label: &'static str, count: usize) -> Vec<X>;

    /// One request of one sample.
    fn squeeze_one<X: Sample>(&mut self, label: &'static str) -> X {
        let mut v = self.squeeze::<X>(label, 1);
        v.swap_remove(0)
    }
}

/// The roles that do not supply messages ([`Record`], [`Check`]): one generic replay of a schedule
/// serves both the verifier and the tag.
pub trait Replay: Role {
    /// The empty message.
    fn no_msg<X>() -> Self::Msg<X>;
}

/// The words of `parts`, and whether they number `count · X::WORDS`.
/// Absorb `parts` in `to_words`'s layout, a value at a time through `word`, with no copy of the
/// whole: the duplex absorbs word by word, so the state is the one their concatenation leaves.
/// The closing empty absorb resets the squeeze position, as an absorb of no words also does.
/// Returns whether the parts hold `count` values.
fn absorb_parts<X: Wire>(duplex: &mut Duplex, count: usize, parts: &[&[X]], word: &mut Vec<Fq>) -> bool {
    word.resize(X::WORDS, Fq::ZERO);
    for x in parts.iter().flat_map(|part| part.iter()) {
        x.write_words(word);
        duplex.absorb(word);
    }
    duplex.absorb(&[]);
    parts.iter().map(|part| part.len()).sum::<usize>() == count
}

/// Absorb `words` one at a time, as one absorb, and return whether they number `count`.
fn absorb_each(duplex: &mut Duplex, count: usize, words: impl Iterator<Item = Fq>) -> bool {
    let mut n = 0;
    for w in words {
        duplex.absorb(&[w]);
        n += 1;
    }
    duplex.absorb(&[]);
    n == count
}

/// One request: `count · X::KIND.elems()` elements, decoded per sample.
fn squeeze_from<X: Sample>(duplex: &mut Duplex, count: usize) -> Vec<X> {
    let per = X::KIND.elems();
    let mut elems = vec![Fq::ZERO; count * per];
    duplex.squeeze(&mut elems);
    elems.chunks_exact(per).map(X::from_elems).collect()
}

// ---------------------------------------------------------------------------------------------

/// Records the I/O pattern and the tape's length. No hashing, and it never reads the data it is
/// given: v1's 2^20-witness step records without touching anything witness-sized.
#[derive(Debug, Default)]
pub struct Record {
    pattern: Vec<PatternOp<'static>>,
    tape_words: usize,
}

impl Record {
    pub fn new() -> Record {
        Record::default()
    }
    /// The recorded I/O pattern, for [`tag`](crate::pattern::tag).
    pub fn pattern(&self) -> &[PatternOp<'static>] {
        &self.pattern
    }
    /// The number of words sent: the proof is 8 times this many bytes.
    pub fn tape_words(&self) -> usize {
        self.tape_words
    }
}

impl Role for Record {
    type Msg<X> = ();

    fn absorb<X: Wire>(&mut self, label: &'static str, count: usize, _: &[&[X]]) {
        self.pattern.push(PatternOp::Absorb { label: label.as_bytes(), elems: (count * X::WORDS) as u64 });
    }

    fn absorb_words(&mut self, label: &'static str, count: usize, _: impl Iterator<Item = Fq>) {
        self.pattern.push(PatternOp::Absorb { label: label.as_bytes(), elems: count as u64 });
    }

    fn send<X: Wire>(&mut self, label: &'static str, count: usize, _: ()) -> Vec<X> {
        self.pattern.push(PatternOp::Absorb { label: label.as_bytes(), elems: (count * X::WORDS) as u64 });
        self.tape_words += count * X::WORDS;
        vec![X::default(); count]
    }

    fn squeeze<X: Sample>(&mut self, label: &'static str, count: usize) -> Vec<X> {
        let count32 = u32::try_from(count).expect("a squeeze request fits the frame's LE4 count");
        self.pattern.push(PatternOp::Squeeze { label: label.as_bytes(), kind: X::KIND, count: count32 });
        vec![X::default(); count]
    }
}

impl Replay for Record {
    fn no_msg<X>() {}
}

// ---------------------------------------------------------------------------------------------

/// The prover's role: hashes with the duplex, and every sent message goes on the tape. The tape is
/// the proof.
#[derive(Clone, Debug)]
pub struct Hash {
    duplex: Duplex,
    tape: Vec<Fq>,
    scratch: Vec<Fq>,
    consistent: bool,
}

/// A message or absorb did not have the count its schedule names: a prover or backend bug.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CountMismatch;

impl Hash {
    /// A fresh sponge under `tag`, an empty tape.
    pub fn new(tag: Tag) -> Hash {
        Hash { duplex: Duplex::new(tag), tape: Vec::new(), scratch: Vec::new(), consistent: true }
    }
    /// The tape, if every operation had its named count.
    pub fn finish(self) -> Result<Vec<Fq>, CountMismatch> {
        if self.consistent { Ok(self.tape) } else { Err(CountMismatch) }
    }
}

impl Role for Hash {
    type Msg<X> = Vec<X>;

    fn absorb<X: Wire>(&mut self, _label: &'static str, count: usize, parts: &[&[X]]) {
        self.consistent &= absorb_parts(&mut self.duplex, count, parts, &mut self.scratch);
    }

    fn absorb_words(&mut self, _label: &'static str, count: usize, words: impl Iterator<Item = Fq>) {
        self.consistent &= absorb_each(&mut self.duplex, count, words);
    }

    fn send<X: Wire>(&mut self, _label: &'static str, count: usize, mut msg: Vec<X>) -> Vec<X> {
        self.consistent &= msg.len() == count;
        msg.resize(count, X::default());
        let words = pgl_arith::codec::to_words(&msg);
        self.tape.extend_from_slice(&words);
        self.duplex.absorb(&words);
        msg
    }

    fn squeeze<X: Sample>(&mut self, _label: &'static str, count: usize) -> Vec<X> {
        squeeze_from(&mut self.duplex, count)
    }
}

// ---------------------------------------------------------------------------------------------

/// The verifier's role: hashes with the duplex, and every sent message is read from a tape of
/// canonical words (the decoded proof). Reads past the end yield defaults and are reported by
/// [`Check::finish`]; the step verifier checks the length first, so this is a second line.
#[derive(Clone, Debug)]
pub struct Check<'p> {
    duplex: Duplex,
    tape: &'p [Fq],
    pos: usize,
    scratch: Vec<Fq>,
    consistent: bool,
}

impl<'p> Check<'p> {
    /// A fresh sponge under `tag`, reading `tape`.
    pub fn new(tag: Tag, tape: &'p [Fq]) -> Check<'p> {
        Check { duplex: Duplex::new(tag), tape, pos: 0, scratch: Vec::new(), consistent: true }
    }
    /// Whether every operation had its count and the schedule consumed the tape exactly.
    pub fn finish(self) -> bool {
        self.consistent && self.pos == self.tape.len()
    }
}

impl Role for Check<'_> {
    type Msg<X> = ();

    fn absorb<X: Wire>(&mut self, _label: &'static str, count: usize, parts: &[&[X]]) {
        self.consistent &= absorb_parts(&mut self.duplex, count, parts, &mut self.scratch);
    }

    fn absorb_words(&mut self, _label: &'static str, count: usize, words: impl Iterator<Item = Fq>) {
        self.consistent &= absorb_each(&mut self.duplex, count, words);
    }

    fn send<X: Wire>(&mut self, _label: &'static str, count: usize, _: ()) -> Vec<X> {
        let n = count * X::WORDS;
        let start = self.pos.min(self.tape.len());
        let end = (self.pos + n).min(self.tape.len());
        self.scratch.clear();
        self.scratch.extend_from_slice(&self.tape[start..end]);
        if self.scratch.len() < n {
            self.consistent = false;
            self.scratch.resize(n, Fq::ZERO);
        }
        self.pos += n;
        self.duplex.absorb(&self.scratch);
        pgl_arith::codec::from_words(&self.scratch)
    }

    fn squeeze<X: Sample>(&mut self, _label: &'static str, count: usize) -> Vec<X> {
        squeeze_from(&mut self.duplex, count)
    }
}

impl Replay for Check<'_> {
    fn no_msg<X>() {}
}
