//! `vectors/rq/ajtai.json`: `A·w` for (κ, m) ∈ {(1,1), (1,3), (2,3), (3,2), (2,4)}, `A` row-major.
//! Shapes with m = 3 have no step, so this calls the commitments directly: they are shape-free.
//! The prover's `commit_blinded` runs on a `Secret` witness, on one thread and on several, and the
//! IVC verifier's `support::commitment::commit` on a public one.

use alloc::vec::Vec;
use pgl_testvec::load;

use super::rqs;
use crate::support::backend::{Reason, SecretVec, commit_blinded};
use crate::support::commitment::{CommitKey, KeySource, commit, key_element};

#[test]
fn ajtai_json() {
    for case in &load("rq/ajtai.json").cases {
        let (kappa, m) = (case.u64("kappa") as usize, case.u64("m") as usize);
        let key = CommitKey::new(kappa, m, KeySource::Explicit(rqs(case, "A"))).unwrap();
        let (w, want, label) = (rqs(case, "w"), rqs(case, "commitment"), case.str("label"));
        let classified = SecretVec::new(w.clone());
        for threads in [1, 3] {
            let secret = SecretVec::from_secrets(commit_blinded(&key, threads, key.m(), |j| classified[j]));
            assert_eq!(secret.declassify(Reason::Export), want, "{label}: secret witness, {threads} threads");
        }
        assert_eq!(commit(&key, |j| w[j]), want, "{label}: public witness");
    }
}

#[test]
fn masked_dot_product_agrees_with_public_commitment_across_chunk_sizes() {
    for m in [7, 31, 32, 33, 257] {
        let key = CommitKey::new(2, m, KeySource::Seed([11; 32])).unwrap();
        let w: Vec<_> = (0..m).map(|j| key_element(&[19; 32], 0, j as u64)).collect();
        let expected = commit(&key, |j| w[j]);
        let classified = SecretVec::new(w);
        for threads in [1, 2] {
            let sum = SecretVec::from_secrets(commit_blinded(&key, threads, m, |j| classified[j]));
            assert_eq!(sum.declassify(Reason::Export), expected, "{m} columns, {threads} threads");
        }
    }
}

#[test]
fn batched_key_commit_and_blinded_commit_match_reference_at_tail_sizes() {
    let seed = [23u8; 32];
    let kappa = 3;
    for m in [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17] {
        let key = CommitKey::new(kappa, m, KeySource::Seed(seed)).unwrap();
        let dense: Vec<pgl_arith::Rq> = (0..m).map(|j| key_element(&[29; 32], 0, j as u64)).collect();
        let sparse: Vec<pgl_arith::Rq> = (0..m)
            .map(|j| if j % 3 == 0 { dense[j] } else { pgl_arith::Rq::ZERO })
            .collect();
        let zeros = alloc::vec![pgl_arith::Rq::ZERO; m];

        for (label, w) in [("dense", &dense), ("sparse", &sparse), ("zeros", &zeros)] {
            let mut reference = alloc::vec![pgl_arith::Rq::ZERO; kappa];
            for (row, acc) in reference.iter_mut().enumerate() {
                for (col, &wj) in w.iter().enumerate() {
                    *acc += key_element(&seed, row as u32, col as u64) * wj;
                }
            }
            assert_eq!(commit(&key, |j| w[j]), reference, "{label} commit m={m}");
            let classified = SecretVec::new(w.clone());
            for threads in [1, 2, 4] {
                let blinded = SecretVec::from_secrets(commit_blinded(&key, threads, m, |j| classified[j]));
                assert_eq!(
                    blinded.declassify(Reason::Export),
                    reference,
                    "{label} commit_blinded m={m} threads={threads}"
                );
            }
        }
    }
}

#[test]
fn toom8_commit_and_blinded_commit_match_schoolbook_on_remainders_and_maximal_witness() {
    let seed = [31u8; 32];
    let kappa = 3;
    let max_rq = pgl_arith::Rq::from_coeffs([pgl_arith::Fq::from_canonical(pgl_arith::Q - 1).unwrap(); pgl_arith::D]);
    let multi_batch = (crate::support::par::threads() * 8 + 3).max(35);
    for m in [0usize, 1, 2, 3, 4, 5, 7, 9, 15, 16, 17, 19, 20, 31, 32, 33, multi_batch] {
        let key = CommitKey::new(kappa, m, KeySource::Seed(seed)).unwrap();
        let maximal = alloc::vec![max_rq; m];
        let sparse: Vec<_> = (0..m)
            .map(|j| if j % 5 == 0 { max_rq } else { pgl_arith::Rq::ZERO })
            .collect();
        for (label, w) in [("maximal", &maximal), ("sparse", &sparse)] {
            let mut reference = alloc::vec![pgl_arith::Rq::ZERO; kappa];
            for (row, acc) in reference.iter_mut().enumerate() {
                for (col, &wj) in w.iter().enumerate() {
                    *acc += key_element(&seed, row as u32, col as u64) * wj;
                }
            }
            assert_eq!(commit(&key, |j| w[j]), reference, "{label} commit m={m}");
            let classified = SecretVec::new(w.clone());
            for threads in [1, 2, 4] {
                let blinded = SecretVec::from_secrets(commit_blinded(&key, threads, m, |j| classified[j]));
                assert_eq!(
                    blinded.declassify(Reason::Export),
                    reference,
                    "{label} commit_blinded m={m} threads={threads}"
                );
            }
        }
    }
}
