//! Every changed field of the proof and every changed named value is refused. The changed proofs
//! are adapted from SuperNeo at commit `b4e170d`, `crates/ns-compress/tests/argument.rs`
//! (Apache-2.0; see `NOTICE`).

use std::boxed::Box;
use std::format;
use std::string::String;
use std::vec;
use std::vec::Vec;

use pgl_arith::{D, E};

use super::{accepts, fixture, honest, pinned, replayed};
use crate::compress::verifier::checks;
use crate::compress::{self, CompressError, Proof, Run};

/// The argument's checks alone at the verifier's draws, without the fresh checks and `ClaimCheck`.
fn argument(runs: &[Run<'_>], proof: &Proof) -> Result<(), CompressError> {
    let (layout, _, drawn) = replayed(runs, proof);
    let rho: Vec<Vec<E>> = drawn.fresh.iter().map(|(_, _, rho)| rho.clone()).collect();
    checks(pinned(), &compress::claims(runs, &rho), &layout, proof, &drawn)
}

type Change = (String, Box<dyn Fn(&mut Proof)>);

#[test]
fn every_changed_field_of_the_proof_is_refused() {
    let f = fixture();
    let runs = f.runs(&[0, 1]);
    let proof = honest();
    let flip = |bytes: &mut Vec<u8>, at: usize| bytes[at] ^= 1;
    let mut changes: Vec<Change> = vec![
        ("the value of W".into(), Box::new(|p| p.witness_value += E::ONE)),
        ("fewer rounds".into(), Box::new(|p| p.rounds.truncate(1))),
        ("one more round".into(), Box::new(|p| p.rounds.push([E::ZERO; 4]))),
        ("the key part".into(), Box::new(|p| p.key_part += E::ONE)),
        ("the value of the key".into(), Box::new(|p| p.key_value += E::ONE)),
        ("fewer key rounds".into(), Box::new(|p| p.key_rounds.truncate(14))),
        ("one more key round".into(), Box::new(|p| p.key_rounds.push([E::ZERO; 3]))),
        ("a run's fresh sum-check removed".into(), Box::new(|p| {
            p.fresh.pop();
        })),
        ("a fresh round fewer".into(), Box::new(|p| {
            p.fresh[1].pop();
        })),
        ("a fresh round's coefficient fewer".into(), Box::new(|p| {
            p.fresh[0][3].pop();
        })),
        ("the fresh sum-checks swapped".into(), Box::new(|p| p.fresh.swap(0, 1))),
        ("a claim's named values removed".into(), Box::new(|p| {
            p.named.pop();
        })),
        ("a claim's named values added".into(), Box::new(|p| p.named.push(p.named[0].clone()))),
        ("a matrix's named values removed".into(), Box::new(|p| {
            p.named[1].eval_a.pop();
        })),
        ("the commitments swapped".into(), Box::new(|p| core::mem::swap(&mut p.witness_commitment, &mut p.inverse_commitment))),
    ];
    let rounds = proof.rounds.len();
    for round in [0, rounds / 2, rounds - 1] {
        for coefficient in 0..4 {
            changes.push((format!("round {round}, coefficient {coefficient}"), Box::new(move |p| p.rounds[round][coefficient] += E::ONE)));
        }
    }
    let fresh_rounds = proof.fresh[0].len();
    for run in 0..2 {
        for round in [0, fresh_rounds / 2, fresh_rounds - 1] {
            for coefficient in [0, 1, proof.fresh[run][round].len() - 1] {
                changes.push((format!("run {run}'s fresh round {round}, coefficient {coefficient}"), Box::new(move |p| p.fresh[run][round][coefficient] += E::ONE)));
            }
        }
    }
    for round in 0..proof.key_rounds.len() {
        for coefficient in 0..3 {
            changes.push((format!("key round {round}, coefficient {coefficient}"), Box::new(move |p| p.key_rounds[round][coefficient] += E::ONE)));
        }
    }
    for k in 0..proof.inverse_values.len() {
        changes.push((format!("the value of V's column {k}"), Box::new(move |p| p.inverse_values[k] += E::ONE)));
    }
    for (name, length) in [("W's commitment", proof.witness_commitment.len()), ("V's commitment", proof.inverse_commitment.len()), ("the opening", proof.opening.len())] {
        for at in [0, length / 2, length - 1] {
            changes.push((
                format!("{name}, byte {at}"),
                Box::new(move |p| match name {
                    "W's commitment" => flip(&mut p.witness_commitment, at),
                    "V's commitment" => flip(&mut p.inverse_commitment, at),
                    _ => flip(&mut p.opening, at),
                }),
            ));
        }
        changes.push((
            format!("{name} with one more byte"),
            Box::new(move |p| match name {
                "W's commitment" => p.witness_commitment.push(0),
                "V's commitment" => p.inverse_commitment.push(0),
                _ => p.opening.push(0),
            }),
        ));
    }
    for (name, change) in &changes {
        let mut changed = proof.clone();
        change(&mut changed);
        assert_ne!(&changed, proof, "{name} changes the proof");
        assert!(accepts(&runs, &changed).is_err(), "{name} is refused");
    }
}

/// Each named value changed is refused by its claim's check, and, with the checks passed over, by
/// the argument: the value is in the transcript and in the claimed sum. `FreshCheck` reads lane 0
/// alone, so a fresh claim's other lanes are the argument's to refuse.
#[test]
fn every_named_value_is_bound_by_its_check_and_by_the_argument() {
    let f = fixture();
    let runs = f.runs(&[0, 1]);
    argument(&runs, honest()).expect("the honest argument");
    let mut changes: Vec<(String, usize, usize, Option<usize>)> = Vec::new();
    for claim in 0..4 {
        for lane in [0, D / 2, D - 1] {
            changes.push((format!("claim {claim}'s Eval_K, lane {lane}"), claim, lane, None));
            for m in 0..4 {
                changes.push((format!("claim {claim}'s Eval_A {m}, lane {lane}"), claim, lane, Some(m)));
            }
        }
    }
    for (name, claim, lane, matrix) in &changes {
        let mut changed = honest().clone();
        let named = &mut changed.named[*claim];
        match matrix {
            None => named.eval_k[*lane] += E::ONE,
            Some(m) => named.eval_a[*m][*lane] += E::ONE,
        }
        let refused = accepts(&runs, &changed);
        match (claim, lane) {
            (0 | 1, _) => assert_eq!(refused, Err(CompressError::Rejected("a run's named values fail its accumulator's check")), "{name}"),
            (_, 0) => assert_eq!(refused, Err(CompressError::Rejected("a run's fresh sum-check ends in another value")), "{name}"),
            _ => assert!(matches!(refused, Err(CompressError::Rejected(_))), "{name}: {refused:?}"),
        }
        assert!(argument(&runs, &changed).is_err(), "{name}: the argument alone refuses it");
    }
}
