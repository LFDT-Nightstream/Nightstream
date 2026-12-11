//! Honest arguments of one to four runs verify, a run of one step among them.

use std::vec;
use std::vec::Vec;

use pgl_arith::{E, Fq, Rq};

use super::{Rng, accepts, fixture, honest, pinned, prove, prove_runs};
use crate::tests::compress::small_key;
use crate::support::backend::{Assignment, Cpu, Secret};
use crate::circuit::ccs::{Ccs, Cell, row};
use crate::compress::key::SEED;
use crate::compress::{self, CompressError, ProverKey, Run, RunWitness, layout as layout_of};
use crate::folding::{LaneAccInstance, LaneFresh, LaneSetup, Layout as LaneLayout};
use crate::support::commitment::KeySpec;
use crate::circuit::ccs::shape::Profile;

/// The same runs give the same proof, so the vectors of `vectors/compressed/` regenerate unchanged.
#[test]
fn the_prover_is_deterministic() {
    assert_eq!(&prove(&[0, 1]).expect("an honest proof"), honest());
}

#[test]
fn honest_arguments_of_one_to_four_runs_verify() {
    let f = fixture();
    let layout = layout_of(&f.runs(&[0, 1, 2, 3]), pinned().blocks()).expect("a layout");
    assert_eq!((layout.witness_vars, layout.inverse_vars, layout.table_witness_vars), (16, 16, 14), "the tests' row holds four runs, seven claims");
    assert_eq!((layout.cells.len(), layout.tables().count()), (7, 3), "a running claim for each run of two steps or more, a fresh claim for each run");
    accepts(&f.runs(&[0, 1]), honest()).expect("two runs");
    for which in [&[0][..], &[1], &[3], &[3, 0], &[0, 1, 2], &[2, 0, 3, 1]] {
        let proof = prove(which).expect("an honest proof");
        accepts(&f.runs(which), &proof).unwrap_or_else(|e| panic!("runs {which:?}: {e:?}"));
    }
}

#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore = "requires an Apple GPU"]
fn metal_folded_argument_matches_the_cpu_proof() {
    let (mut prover, _) = ProverKey::deferred_pinned(&SEED, pinned().blocks()).unwrap();
    prover.require_metal().unwrap();
    let runs = fixture().runs(&[0, 1]);
    let proof = prove_runs(&prover, &runs, &[0, 1]).unwrap();
    assert_eq!(&proof, honest());
    accepts(&runs, &proof).unwrap();
}

#[test]
fn deferred_key_checks_the_polynomial_before_general_opening() {
    let blocks = pinned().blocks();
    let (deferred, shared) = ProverKey::deferred_pinned(&SEED, blocks).unwrap();
    assert!(shared.words.get().is_none());
    let runs = fixture().runs(&[0, 1]);
    let proof = prove_runs(&deferred, &runs, &[0, 1]).unwrap();
    assert_eq!(&proof, honest());
    accepts(&runs, &proof).unwrap();
    assert!(shared.words.get().is_some());

    let (corrupt, shared) = ProverKey::deferred_pinned(&SEED, blocks).unwrap();
    let mut words = crate::compress::key_words(&SEED, blocks);
    words[0] ^= 1;
    assert!(shared.words.set(alloc::sync::Arc::new(words)).is_ok());
    assert!(matches!(prove_runs(&corrupt, &runs, &[0, 1]), Err(CompressError::Key(_))));
    assert!(matches!(ProverKey::deferred_pinned(&[1; 32], blocks), Err(CompressError::Key(_))));
    assert!(matches!(ProverKey::deferred_pinned(&SEED, blocks + 1), Err(CompressError::Layout(_))));
}

#[test]
fn factored_direct_rounds_match_linear_and_quadratic_ccs() {
    use crate::circuit::ccs::Term;
    use crate::folding::sumcheck::direct::DirectFresh;
    use crate::support::sumcheck::{eq_at, eq_val, eval};
    let half = E::from_base(Fq::reduce(2).inv());
    let u = E { re: Fq::ZERO, im: Fq::ONE };
    for linear in [true, false] {
        let a = vec![Cell { row: 2, col: 1, val: Fq::ONE }];
        let (b_row, terms) = if linear {
            (2, vec![Term { coeff: Fq::ONE, mats: vec![0] }, Term { coeff: -Fq::ONE, mats: vec![1] }])
        } else {
            (3, vec![Term { coeff: Fq::ONE, mats: vec![0, 1] }])
        };
        let b = vec![Cell { row: b_row, col: 1, val: Fq::ONE }];
        let ccs = Ccs::new(4, 4, vec![a, b], terms, 0).unwrap();
        let layout = LaneLayout::from_spans(4, 4, 41, 4, &[]).unwrap();
        let setup = LaneSetup::new(ccs, layout, Profile::V1, KeySpec::Seed(SEED)).unwrap();
        let z = [Fq::ONE, Fq::ONE, Fq::ZERO, Fq::ZERO].into_iter().map(Secret::new).collect();
        let instance = DirectFresh::new(&setup, z).unwrap();
        let gamma = E::ONE + u;
        for alpha in [[half, E::ONE], [E::ZERO, half], [u, E::ZERO]] {
            let truth = |x: [E; 2]| {
                let a = eq_at(&x, 2);
                let b = eq_at(&x, b_row as usize);
                let residual = if linear { a - b } else { a * b };
                eq_val(&alpha, &x) * gamma * residual
            };
            let mut first = true;
            let mut claim = E::ZERO;
            let first_challenge = if alpha[0] == E::ZERO { E::ONE } else { u };
            let (rho, _) = DirectFresh::batched_sumcheck(&[&instance], &alpha, gamma, E::ONE, &mut |full, tail| {
                assert_eq!(tail.len(), if linear { 1 } else { 2 });
                assert_eq!(full, compress::factored::unpack(tail, alpha[usize::from(!first)], claim));
                for x in [E::ZERO, E::ONE, half, u, u + E::ONE] {
                    let expected = if first { truth([x, E::ZERO]) + truth([x, E::ONE]) } else { truth([first_challenge, x]) };
                    assert_eq!(eval(full, x), expected);
                }
                let challenge = if first { first_challenge } else { half };
                first = false;
                claim = eval(full, challenge);
                challenge
            }).unwrap();
            assert_eq!(rho, [first_challenge, half]);
        }
    }
}

#[test]
fn a_run_of_one_step_has_its_fresh_claim_alone() {
    let f = fixture();
    let runs = f.runs(&[3]);
    let layout = layout_of(&runs, pinned().blocks()).expect("a layout");
    assert_eq!((layout.cells.len(), layout.tables().count(), layout.table_witness_len), (1, 0, 0));
    let proof = prove(&[3]).expect("an honest proof");
    assert!(proof.fresh_only.is_none(), "20-digit toy layout falls back to the general argument");
    accepts(&runs, &proof).expect("the run of one step");

    let span_cols = 64usize;
    let span_elems = 64usize;
    let spans: Vec<crate::folding::Span> = (0..span_cols - 9).map(|i| if i % 2 == 0 { crate::folding::Span::Lane } else { crate::folding::Span::Field }).collect();
    let span_layout = LaneLayout::from_spans(span_cols, span_elems, 41, 9, &spans).expect("span layout");
    let mut rng = Rng(0x51a9_f7e5);
    let mut z: Vec<Fq> = vec![Fq::ZERO; span_cols];
    z[0] = Fq::ONE;
    for slot in &mut z[1..9] {
        *slot = rng.fq();
    }
    for (i, s) in spans.iter().enumerate() {
        z[9 + i] = match s {
            crate::folding::Span::Lane => match i % 3 { 0 => Fq::ZERO, 1 => Fq::ONE, _ => -Fq::ONE },
            crate::folding::Span::Field => rng.fq(),
        };
    }
    let mut m0 = Vec::new();
    let mut m1 = Vec::new();
    let mut m2 = Vec::new();
    let mut m3 = Vec::new();
    for r in 0..32u32 {
        let a_col = 9 + ((r as usize) % (span_cols - 9));
        let b_col = 9 + (((r as usize) * 3 + 1) % (span_cols - 9));
        let s_col = 9 + (((r as usize) * 5 + 2) % (span_cols - 9));
        m0.push(Cell { row: r, col: a_col as u32, val: Fq::ONE });
        m1.push(Cell { row: r, col: b_col as u32, val: Fq::ONE });
        let rhs = z[a_col] * z[b_col] + if r % 4 == 0 {
            m3.push(Cell { row: r, col: s_col as u32, val: Fq::ONE });
            let sq = z[s_col] * z[s_col];
            sq * sq * sq * z[s_col]
        } else {
            Fq::ZERO
        };
        m2.push(Cell { row: r, col: 0, val: rhs });
    }
    let ccs = Ccs::new(32, span_cols, vec![m0, m1, m2, m3], row::terms().to_vec(), 4).expect("ccs");
    let setup = LaneSetup::new(ccs, span_layout, Profile::V1, KeySpec::Seed(SEED)).expect("setup");
    let cpu = Cpu::default();
    let z_sec: Assignment = z.iter().copied().map(Secret::new).collect();
    let acc = LaneAccInstance::zero(setup.verifier_key().shape());
    let (fresh_inst, cm) = LaneFresh::new(&setup, &cpu, z_sec.clone()).expect("fresh");
    let pub_state = fresh_inst.public().to_vec();
    let run_stmt = Run::of_setup(&setup, 1, &acc, cm.elements(), &pub_state).expect("run");

    let (deferred, dense_key) = ProverKey::deferred_pinned(&SEED, pinned().blocks()).unwrap();
    let one_proof = compress::prove(&deferred, &[run_stmt], vec![RunWitness { running: None, instance: fresh_inst }]).expect("direct fresh proof");
    assert!(dense_key.words.get().is_none());
    let fresh_proof = one_proof.fresh_only.as_ref().expect("direct fresh-only proof");
    assert_eq!(fresh_proof.named.len(), 1);
    assert_eq!(fresh_proof.fresh.len(), 1);
    accepts(&[run_stmt], &one_proof).expect("direct fresh-only verifies");

    let (f1, _) = LaneFresh::new(&setup, &cpu, z_sec.clone()).expect("f1");
    let (f2, _) = LaneFresh::new(&setup, &cpu, z_sec).expect("f2");
    let pair_runs = [run_stmt, run_stmt];
    let pair_proof = compress::prove(
        small_key(),
        &pair_runs,
        vec![RunWitness { running: None, instance: f1 }, RunWitness { running: None, instance: f2 }],
    )
    .expect("batched direct fresh-only");
    let pair_fresh = pair_proof.fresh_only.as_ref().expect("batched direct fresh-only");
    assert_eq!(pair_fresh.fresh.len(), 1, "shared fresh sum-check batch");
    assert_eq!(pair_fresh.named.len(), 2);
    accepts(&pair_runs, &pair_proof).expect("batched direct fresh-only verifies");

    let mut bad_named = pair_proof.clone();
    bad_named.fresh_only.as_mut().unwrap().named[1][0] += E::ONE;
    assert!(accepts(&pair_runs, &bad_named).is_err());
    let mut bad_round = pair_proof.clone();
    let compress::FreshMainRounds::Factored(rounds) = &mut bad_round.fresh_only.as_mut().unwrap().rounds else { panic!("expected factored proof") };
    rounds[0][0] += E::ONE;
    assert!(accepts(&pair_runs, &bad_round).is_err());
    let mut bad_val = pair_proof.clone();
    bad_val.fresh_only.as_mut().unwrap().witness_value += E::ONE;
    assert!(accepts(&pair_runs, &bad_val).is_err());
    let mut bad_fresh_round = pair_proof.clone();
    bad_fresh_round.fresh_only.as_mut().unwrap().fresh[0][0][0] += E::ONE;
    assert!(accepts(&pair_runs, &bad_fresh_round).is_err());
    let mut bad_open = pair_proof.clone();
    bad_open.fresh_only.as_mut().unwrap().opening[0] ^= 1;
    assert!(accepts(&pair_runs, &bad_open).is_err());

    let mut bad_z = z;
    bad_z[9] = Fq::reduce(2);
    let bad_z_sec: Assignment = bad_z.iter().copied().map(Secret::new).collect();
    let bad_df = crate::folding::sumcheck::direct::DirectFresh::new(&setup, bad_z_sec).expect("direct fresh");
    let alpha: Vec<E> = (0..setup.direct_fresh_rounds()).map(|i| E { re: Fq::reduce(13 + i as u64), im: Fq::reduce(29 + 3 * i as u64) }).collect();
    let bad_res = crate::folding::sumcheck::direct::DirectFresh::batched_sumcheck(&[&bad_df], &alpha, E { re: Fq::reduce(7), im: Fq::reduce(11) }, E::ONE, &mut |_, _| E::ONE);
    assert!(bad_res.is_err(), "out-of-range lane column must fail direct fresh sum-check");

    let toy = &f.toys[3];
    let zero = LaneAccInstance::zero(f.setups[1].verifier_key().shape());
    let slack = LaneAccInstance::new(zero.cm().to_vec(), zero.r().to_vec(), zero.generators().clone(), zero.y().to_vec(), zero.beta().to_vec(), *zero.e(), Rq::constant(Fq::ONE));
    assert_eq!(Run::of_setup(&f.setups[1], 1, &slack, &toy.fresh, &toy.state).err(), Some(CompressError::Statement("after one step U_1 is the starting accumulator")));
}
