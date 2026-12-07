//! A replay in the documented order draws the verifier's challenges, and another order does not.
//! The transcript's order is adapted from SuperNeo at commit `b4e170d`,
//! `crates/ns-compress/tests/unit/transcript_order.rs` (Apache-2.0; see `NOTICE`).

use std::collections::HashMap;
use std::vec;
use std::vec::Vec;

use pgl_arith::{E, Fq};
use pgl_hash::pattern::tag;
use pgl_hash::{Hash, Record, Role};

use super::{fixture, honest, pinned, replayed};
use crate::compress::transcript::{Counts, DOMAIN, SESSION, byte_words};
use crate::compress::verifier::{Draws, checks};
use crate::compress::weights::Challenges;
use crate::compress::{self, Proof, Run, claim};

/// One operation of the documented schedule (`transcript`'s table): an absorb of words, or a
/// squeeze of elements of E or of F.
enum Step {
    Absorb(&'static str, Vec<Fq>),
    SqueezeE(&'static str, usize),
    SqueezeF(&'static str, usize),
}

fn words_of(values: &[E]) -> Vec<Fq> {
    values.iter().flat_map(|value| [value.re, value.im]).collect()
}

/// The schedule as `transcript`'s table writes it, with this proof's messages.
fn schedule(key: &[u8], runs: &[Run<'_>], proof: &Proof, counts: &Counts) -> Vec<Step> {
    let mut steps = vec![Step::Absorb("compress/key", byte_words(key))];
    steps.extend(runs.iter().map(|run| Step::Absorb("compress/run", claim::run_words(run))));
    steps.push(Step::Absorb("compress/W", byte_words(&proof.witness_commitment)));
    for (run, rounds) in runs.iter().zip(&proof.fresh) {
        steps.push(Step::SqueezeE("compress/alpha", run.fresh_counts().rounds));
        steps.push(Step::SqueezeE("compress/gamma", 1));
        for round in rounds {
            steps.push(Step::Absorb("compress/fresh_round", words_of(round)));
            steps.push(Step::SqueezeE("compress/fresh_rho", 1));
        }
    }
    steps.extend(proof.named.iter().map(|named| Step::Absorb("compress/claim", claim::named_words(named))));
    steps.push(Step::SqueezeF("compress/tau", 4));
    steps.push(Step::Absorb("compress/V", byte_words(&proof.inverse_commitment)));
    let claims = counts.named.len();
    for (label, count) in [("compress/omega", 1), ("compress/delta", 1), ("compress/mu", 1), ("compress/psi", 4), ("compress/xi", claims), ("compress/lambda", claims), ("compress/beta", counts.span)] {
        steps.push(Step::SqueezeE(label, count));
    }
    for round in &proof.rounds {
        steps.push(Step::Absorb("compress/round", words_of(round)));
        steps.push(Step::SqueezeE("compress/rho", 1));
    }
    steps.push(Step::Absorb("compress/value", words_of(&[proof.witness_value])));
    steps.push(Step::Absorb("compress/inverses", words_of(&proof.inverse_values)));
    steps.push(Step::Absorb("compress/key_part", words_of(&[proof.key_part])));
    steps.push(Step::SqueezeE("compress/column", 2));
    for round in &proof.key_rounds {
        steps.push(Step::Absorb("compress/key_round", words_of(round)));
        steps.push(Step::SqueezeE("compress/zeta", 1));
    }
    steps.push(Step::Absorb("compress/key_value", words_of(&[proof.key_value])));
    steps.push(Step::SqueezeF("compress/session", 4));
    steps
}

#[derive(Default)]
struct Drawn {
    e: HashMap<&'static str, Vec<E>>,
    f: HashMap<&'static str, Vec<Fq>>,
}

fn walk<R: Role>(role: &mut R, steps: &[Step]) -> Drawn {
    let mut drawn = Drawn::default();
    for step in steps {
        match step {
            Step::Absorb(label, words) => role.absorb_words(label, words.len(), words.iter().copied()),
            Step::SqueezeE(label, count) => drawn.e.entry(label).or_default().extend(role.squeeze::<E>(label, *count)),
            Step::SqueezeF(label, count) => drawn.f.entry(label).or_default().extend(role.squeeze::<Fq>(label, *count)),
        }
    }
    drawn
}

/// The steps replayed on DR-008's sponge under the tag of their own pattern.
fn replay(steps: &[Step], counts: &Counts) -> Draws {
    let mut record = Record::new();
    walk(&mut record, steps);
    let mut hash = Hash::new(tag(DOMAIN, &counts.words(), record.pattern()));
    let drawn = walk(&mut hash, steps);
    let (e, f) = (&drawn.e, &drawn.f);
    let one = |label: &str| e[label][0];
    let (mut alphas, mut rhos) = (e["compress/alpha"].iter(), e["compress/fresh_rho"].iter());
    let fresh = counts
        .fresh
        .iter()
        .enumerate()
        .map(|(run, each)| (alphas.by_ref().take(each.rounds).copied().collect(), e["compress/gamma"][run], rhos.by_ref().take(each.rounds).copied().collect()))
        .collect();
    let challenges = Challenges {
        taus: core::array::from_fn(|k| f["compress/tau"][k]),
        omega: one("compress/omega"),
        delta: one("compress/delta"),
        mu: one("compress/mu"),
        psi: core::array::from_fn(|k| e["compress/psi"][k]),
        xi: e["compress/xi"].clone(),
        lambda: e["compress/lambda"].clone(),
        beta: e["compress/beta"].clone(),
    };
    let mut session = SESSION.to_vec();
    session.extend(f["compress/session"].iter().flat_map(|word| word.get().to_le_bytes()));
    Draws { fresh, challenges, rho: e["compress/rho"].clone(), column: e["compress/column"].clone(), zeta: e["compress/zeta"].clone(), session }
}

#[test]
fn a_replay_in_the_documented_order_draws_the_verifiers_challenges_and_another_order_does_not() {
    let f = fixture();
    let runs = f.runs(&[0, 1]);
    let proof = honest();
    let (layout, counts, verifier) = replayed(&runs, proof);
    let key = pinned().to_bytes();
    let steps = schedule(&key, &runs, proof, &counts);
    let replayed = replay(&steps, &counts);
    assert_eq!(replayed, verifier, "the documented schedule is the verifier's");
    let rho: Vec<Vec<E>> = replayed.fresh.iter().map(|(_, _, rho)| rho.clone()).collect();
    let claims_of = compress::claims(&runs, &rho);
    checks(pinned(), &claims_of, &layout, proof, &replayed).expect("the proof verifies at the replayed challenges");

    let tau = steps.iter().position(|step| matches!(step, Step::SqueezeF("compress/tau", _))).expect("τ");
    let mut moved = steps;
    moved.swap(tau, tau + 1);
    let other = replay(&moved, &counts);
    assert_ne!(other.challenges.taus, verifier.challenges.taus, "τ after V's commitment is another τ");
    assert!(checks(pinned(), &claims_of, &layout, proof, &other).is_err(), "and the proof fails at those challenges");

    let witness = schedule(&key, &runs, proof, &counts);
    let first_alpha = witness.iter().position(|step| matches!(step, Step::SqueezeE("compress/alpha", _))).expect("α");
    let mut early = witness;
    let w = early.remove(first_alpha - 1);
    early.insert(first_alpha, w);
    let other = replay(&early, &counts);
    assert_ne!(other.fresh[0].0, verifier.fresh[0].0, "α before W's commitment is another α");
}
