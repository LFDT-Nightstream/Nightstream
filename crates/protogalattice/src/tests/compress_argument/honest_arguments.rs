//! Honest arguments of one to four runs verify, a run of one step among them.

use std::boxed::Box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::vec;
use std::vec::Vec;

use pgl_arith::{Challenge, E, Fq, Rq};

use super::{Rng, accepts, fixture, honest, pinned, prove, prove_runs, prove_runs_on};
use crate::tests::compress::{assert_finishes, small_key};
use crate::backend::{
    Assignment, Backend, BackendError, Cpu, DecideKernels, FreshWitness, LaneDecideJob, LaneJob,
    MaskedCommitter, ResidentWitness, RoundOracle, Secret, SecretVec, StepKernels, Upload,
};
use crate::ccs::{Ccs, Cell, row};
use crate::compress::key::SEED;
use crate::compress::{self, CompressError, ProverKey, Run, RunWitness, layout as layout_of};
use crate::folding::{LaneAccInstance, LaneSetup, Layout as LaneLayout};
use crate::prover::LaneFresh;
use crate::folding::commitment::KeySpec;
use crate::ccs::shape::Profile;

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

#[test]
fn separate_keys_can_prove_concurrently() {
    let runs = fixture().runs(&[0, 1]);
    std::thread::scope(|scope| {
        for _ in 0..2 {
            scope.spawn(|| {
                let (key, _) = ProverKey::deferred_pinned(&SEED, pinned().blocks()).unwrap();
                assert_eq!(&prove_runs(&key, &runs, &[0, 1]).unwrap(), honest());
            });
        }
    });
}

#[test]
fn proofs_that_share_a_fresh_key_finish() {
    fn prove_together(callers: impl FnOnce(&(dyn Fn() + Sync)) + Send + 'static) {
        assert_finishes(|| {
            let (key, _) = ProverKey::deferred_pinned(&SEED, pinned().blocks()).unwrap();
            callers(&|| assert_eq!(&prove_runs(&key, &fixture().runs(&[0, 1]), &[0, 1]).unwrap(), honest()));
        });
    }
    honest();
    prove_together(|prove| {
        std::thread::scope(|scope| {
            scope.spawn(prove);
            scope.spawn(prove);
        });
    });
    for threads in [1, 4] {
        prove_together(move |prove| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            pool.install(|| rayon::join(prove, prove));
        });
    }
}

struct DeviceBackend {
    cpu: Cpu,
    steps: AtomicUsize,
    resident_fresh: bool,
}

struct ResidentStep<'a>(Box<dyn StepKernels<'a> + 'a>);

impl<'a> StepKernels<'a> for ResidentStep<'a> {
    fn commit(&mut self) -> Result<SecretVec<Rq>, BackendError> {
        self.0.commit()
    }

    fn sumcheck(&mut self, alpha: &[E], beta_lo: &[E], gamma: E) -> Result<Box<dyn RoundOracle + '_>, BackendError> {
        self.0.sumcheck(alpha, beta_lo, gamma)
    }

    fn claims(&mut self, point: &[E]) -> Result<SecretVec<Rq>, BackendError> {
        self.0.claims(point)
    }

    fn next_witness(self: Box<Self>, c: &Challenge) -> Result<(), BackendError> {
        self.0.next_witness(c)
    }

    fn fresh_witness(self: Box<Self>) -> Result<SecretVec<Rq>, BackendError> {
        self.0.fresh_witness()
    }

    fn fresh_encoding(self: Box<Self>) -> Result<(FreshWitness, Option<Secret<Fq>>), BackendError> {
        let (FreshWitness::Host(witness), Some(count)) = self.0.fresh_encoding()? else {
            panic!("expected a CPU witness with its span-fit count");
        };
        let resident = crate::backend::upload(&Cpu::default(), witness)?;
        Ok((FreshWitness::Resident(resident), Some(count)))
    }
}

impl Backend for DeviceBackend {
    fn name(&self) -> &'static str {
        "device"
    }
    fn zero_witness(&self, m: usize) -> Result<Box<dyn ResidentWitness>, BackendError> {
        self.cpu.zero_witness(m)
    }
    fn upload_witness(&self, w: Upload) -> Result<Box<dyn ResidentWitness>, BackendError> {
        self.cpu.upload_witness(w)
    }
    fn open_lane_step<'a>(&'a self, job: LaneJob<'a>) -> Result<Box<dyn StepKernels<'a> + 'a>, BackendError> {
        if self.steps.try_update(Ordering::Relaxed, Ordering::Relaxed, |steps| steps.checked_sub(1)).is_err() {
            return Err(BackendError::Device("lost".into()));
        }
        let step = self.cpu.open_lane_step(job)?;
        if self.resident_fresh {
            Ok(Box::new(ResidentStep(step)))
        } else {
            Ok(step)
        }
    }
    fn open_lane_decide<'a>(&'a self, job: LaneDecideJob<'a>) -> Result<Box<dyn DecideKernels + 'a>, BackendError> {
        self.cpu.open_lane_decide(job)
    }
}

#[test]
fn a_backend_without_a_reference_cpu_gives_the_same_proof() {
    let backend = DeviceBackend { cpu: Cpu::default(), steps: AtomicUsize::new(usize::MAX), resident_fresh: false };
    assert!(backend.reference_cpu().is_none());
    assert_eq!(&prove_runs_on(&backend, small_key(), &fixture().runs(&[0, 1]), &[0, 1]).unwrap(), honest());
}

#[test]
fn a_resident_fresh_witness_with_a_span_fit_count_gives_the_cpu_proof() {
    let backend = DeviceBackend { cpu: Cpu::default(), steps: AtomicUsize::new(usize::MAX), resident_fresh: true };
    let proof = prove_runs_on(&backend, small_key(), &fixture().runs(&[0, 1]), &[0, 1]).unwrap();
    assert_eq!(&proof, honest());
}

#[test]
fn a_lost_device_ends_the_proof() {
    let instances = 2;
    let backend = DeviceBackend { cpu: Cpu::default(), steps: AtomicUsize::new(instances), resident_fresh: false };
    let proof = prove_runs_on(&backend, small_key(), &fixture().runs(&[0, 1]), &[0, 1]);
    assert!(matches!(proof, Err(CompressError::Gpu(why)) if why == "lost"));
}

#[test]
fn an_unavailable_gpu_uses_the_cpu() {
    if !MaskedCommitter::is_default() || MaskedCommitter::open().is_err() {
        let (key, _) = ProverKey::deferred_pinned(&SEED, pinned().blocks()).unwrap();
        assert!(key.akita.gpu.is_none());
        assert_eq!(&prove_runs(&key, &fixture().runs(&[0, 1]), &[0, 1]).unwrap(), honest());
    }
}

#[test]
#[ignore = "requires a supported GPU and its feature"]
fn a_gpu_gives_the_cpu_proof() {
    let runs = fixture().runs(&[0, 1]);
    let (key, _) = ProverKey::deferred_pinned(&SEED, pinned().blocks()).unwrap();
    assert!(key.akita.gpu.is_some());
    let gpu = prove_runs(&key, &runs, &[0, 1]).unwrap();
    let (mut cpu, _) = ProverKey::deferred_pinned(&SEED, pinned().blocks()).unwrap();
    cpu.akita.use_cpu();
    assert_eq!(prove_runs(&cpu, &runs, &[0, 1]).unwrap(), gpu);
    accepts(&runs, &gpu).unwrap();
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
    let mut words = crate::folding::commitment::key_words(&SEED, blocks);
    words[0] ^= 1;
    assert!(shared.words.set(alloc::sync::Arc::new(words)).is_ok());
    assert!(matches!(prove_runs(&corrupt, &runs, &[0, 1]), Err(CompressError::Key(_))));
    assert!(matches!(ProverKey::deferred_pinned(&[1; 32], blocks), Err(CompressError::Key(_))));
    assert!(matches!(ProverKey::deferred_pinned(&SEED, blocks + 1), Err(CompressError::Layout(_))));
}

#[test]
fn factored_direct_rounds_match_linear_and_quadratic_ccs() {
    use crate::ccs::Term;
    use crate::prover::direct::DirectFresh;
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
    let setup = LaneSetup::new(ccs.clone(), span_layout.clone(), Profile::V1, KeySpec::Seed(SEED)).expect("setup");
    let cpu = Cpu::default();
    let z_sec: Assignment = z.iter().copied().map(Secret::new).collect();
    let acc = LaneAccInstance::zero(setup.verifier_key().shape());
    let (fresh_inst, cm) = LaneFresh::new(&setup, &cpu, z_sec.clone()).expect("fresh");
    let pub_state = fresh_inst.public().to_vec();
    let run_stmt = Run::of_setup(&setup, 1, &acc, cm.elements(), &pub_state).expect("run");

    let (deferred, dense_key) = ProverKey::deferred_pinned(&SEED, pinned().blocks()).unwrap();
    let one_proof = compress::prove(&deferred, &[run_stmt], vec![RunWitness { running: None, instance: fresh_inst }]).expect("direct fresh proof");
    assert_eq!(deferred.take_fresh_g_pool().groups.len(), 1);
    drop(deferred);
    let (again, _) = LaneFresh::new(&setup, &cpu, z_sec.clone()).expect("fresh");
    assert_eq!(compress::prove(small_key(), &[run_stmt], vec![RunWitness { running: None, instance: again }]).as_ref(), Ok(&one_proof));
    assert!(dense_key.words.get().is_none());
    let fresh_proof = one_proof.fresh_only.as_ref().expect("direct fresh-only proof");
    assert_eq!(fresh_proof.named.len(), 1);
    assert_eq!(fresh_proof.fresh.len(), 1);
    accepts(&[run_stmt], &one_proof).expect("direct fresh-only verifies");
    let independent = LaneSetup::new(ccs, span_layout, Profile::V1, KeySpec::Seed(SEED)).expect("verifier setup");
    let verifier_run = Run::of_setup(&independent, 1, &acc, cm.elements(), &pub_state).expect("verifier run");
    accepts(&[verifier_run], &one_proof).expect("fresh-only verifies with an independent setup");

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
    let bad_df = crate::prover::direct::DirectFresh::new(&setup, bad_z_sec).expect("direct fresh");
    let alpha: Vec<E> = (0..setup.direct_fresh_rounds()).map(|i| E { re: Fq::reduce(13 + i as u64), im: Fq::reduce(29 + 3 * i as u64) }).collect();
    let bad_res = crate::prover::direct::DirectFresh::batched_sumcheck(&[&bad_df], &alpha, E { re: Fq::reduce(7), im: Fq::reduce(11) }, E::ONE, &mut |_, _| E::ONE);
    assert!(bad_res.is_err(), "out-of-range lane column must fail direct fresh sum-check");

    let toy = &f.toys[3];
    let zero = LaneAccInstance::zero(f.setups[1].verifier_key().shape());
    let slack = LaneAccInstance::new(zero.cm().to_vec(), zero.r().to_vec(), zero.generators().clone(), zero.y().to_vec(), zero.beta().to_vec(), *zero.e(), Rq::constant(Fq::ONE));
    assert_eq!(Run::of_setup(&f.setups[1], 1, &slack, &toy.fresh, &toy.state).err(), Some(CompressError::Statement("after one step U_1 is the starting accumulator")));
}

struct DirectFreshRefRun<'a> {
    setup: &'a LaneSetup,
    matrices: &'a [Vec<Cell>],
    terms: &'a [crate::ccs::Term],
    assignment: &'a [Fq],
}

fn reference_direct_fresh_sumcheck(
    runs: &[DirectFreshRefRun<'_>],
    alpha: &[E],
    gamma: E,
    beta: E,
    challenges: &[E],
) -> (Vec<Vec<E>>, Vec<Vec<E>>) {
    use crate::prover::rounds::Interp;
    use crate::support::sumcheck::{eq_table, fold_table};

    let rounds = alpha.len();
    let n = 1usize << rounds;
    let degree = runs[0].setup.direct_fresh_degree();
    let betas: Vec<E> = core::iter::successors(Some(E::ONE), |&p| Some(p * beta)).take(runs.len()).collect();

    let mut mats_e: Vec<Vec<Vec<E>>> = runs
        .iter()
        .map(|run| {
            let mut mats = vec![vec![E::ZERO; n]; run.matrices.len()];
            for (l, cells) in run.matrices.iter().enumerate() {
                for cell in cells {
                    let zv = run.assignment.get(cell.col as usize).copied().unwrap_or(Fq::ZERO);
                    mats[l][cell.row as usize] += E::from_base(cell.val * zv);
                }
            }
            mats
        })
        .collect();

    let mut z_e: Vec<Vec<E>> = runs
        .iter()
        .map(|run| {
            let mut v = vec![E::ZERO; n];
            for &(start, end) in run.setup.lane_ranges() {
                let lo = start.min(n);
                let hi = end.min(n).min(run.assignment.len());
                for (dst, &src) in v[lo..hi].iter_mut().zip(&run.assignment[lo..hi]) {
                    *dst = E::from_base(src);
                }
            }
            v
        })
        .collect();

    let mut lane_e: Vec<Vec<E>> = runs
        .iter()
        .map(|run| {
            let mut v = vec![E::ZERO; n];
            for &(start, end) in run.setup.lane_ranges() {
                for slot in &mut v[start.min(n)..end.min(n)] {
                    *slot = E::ONE;
                }
            }
            v
        })
        .collect();

    let eval_terms = |run_terms: &[crate::ccs::Term], vals: &[E]| -> E {
        let mut sum = E::ZERO;
        for t in run_terms {
            let mut prod = E::from_base(t.coeff);
            for &m in &t.mats {
                prod *= vals[m as usize];
            }
            sum += prod;
        }
        sum
    };

    let interp = Interp::new(degree - 1);
    let mut round_polys = Vec::with_capacity(rounds);
    let mut prefix = E::ONE;

    for round in 0..rounds {
        let eq_tail = eq_table(&alpha[round + 1..], 0);
        let mut evals = vec![E::ZERO; degree];

        for (run, run_spec) in runs.iter().enumerate() {
            let has_lanes = !run_spec.setup.lane_ranges().is_empty();
            let s_count = mats_e[run].len();
            let mut run_evals = vec![E::ZERO; degree];
            let mut vals = vec![E::ZERO; s_count];
            let mut diffs = vec![E::ZERO; s_count];

            for (py, &h) in eq_tail.iter().enumerate() {
                let i = 2 * py;
                let j = i + 1;

                if has_lanes {
                    let w0 = z_e[run][i];
                    let dw = z_e[run][j] - w0;
                    let l0 = lane_e[run][i];
                    let dl = lane_e[run][j] - l0;
                    let mut w = w0;
                    let mut l = l0;
                    for dst in &mut run_evals {
                        *dst += h * (l * w * (w * w - E::ONE));
                        w += dw;
                        l += dl;
                    }
                }

                for l in 0..s_count {
                    vals[l] = mats_e[run][l][i];
                    diffs[l] = mats_e[run][l][j] - vals[l];
                }
                for dst in &mut run_evals {
                    *dst += h * gamma * eval_terms(run_spec.terms, &vals);
                    for (v, d) in vals.iter_mut().zip(&diffs) {
                        *v += *d;
                    }
                }
            }
            for (dst, v) in evals.iter_mut().zip(run_evals) {
                *dst += v * betas[run] * prefix;
            }
        }

        let quotient = interp.coeffs(&evals);
        let full = crate::support::sumcheck::full_round(alpha[round], quotient[0], &quotient[1..]);
        round_polys.push(full);

        let r = challenges[round];
        let a = alpha[round];
        prefix *= (E::ONE - a) * (E::ONE - r) + a * r;
        for run in 0..runs.len() {
            for m in &mut mats_e[run] {
                let len = fold_table(m, &r);
                m.truncate(len);
            }
            let len = fold_table(&mut z_e[run], &r);
            z_e[run].truncate(len);
            let len = fold_table(&mut lane_e[run], &r);
            lane_e[run].truncate(len);
        }
    }

    let final_vals = runs
        .iter()
        .enumerate()
        .map(|(run, run_spec)| {
            let mut out = Vec::with_capacity(mats_e[run].len() + 1);
            out.push(if run_spec.setup.lane_ranges().is_empty() { E::ZERO } else { z_e[run][0] });
            for m in &mats_e[run] {
                out.push(m[0]);
            }
            out
        })
        .collect();

    (round_polys, final_vals)
}

#[test]
fn direct_fresh_differential_power_rows_chunks_and_lanes() {
    use crate::ccs::row;
    use crate::folding::Span;
    use crate::prover::direct::DirectFresh;
    use crate::backend::Reason;

    const BASE_CHUNK: usize = 2048;
    let build = |seed: u64| {
        // 8192 rows = 4 * BASE_CHUNK:
        //   chunk 0 (0..2048):    boolean rows z[c] * (z[c] - 1) = 0 (`all_bool = true`)
        //   chunk 1 (2048..4096): pure quadratic rows a * b - c = 0 (`has_s = false`)
        //   chunk 2 (4096..6144): mixed even-only, odd-only, paired, and absent s^7 rows
        //   chunk 3 (6144..8192): mixed multi-cell linear combinations and sparse s^7 rows
        let rows = 4 * BASE_CHUNK;
        let cols = 4 * BASE_CHUNK;
        let state_width = 4usize;
        let mut spans = vec![Span::Field; cols - 1 - 2 * state_width];
        for idx in (0..5).chain(11..16).chain(119..183) {
            spans[idx] = Span::Lane;
        }
        spans[256 - (1 + 2 * state_width)..].fill(Span::Lane);
        let layout = LaneLayout::from_spans(cols, 512, 41, 2 * state_width + 1, &spans).unwrap();

        let mut x = seed;
        let mut next_fq = || {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            Fq::reduce(x)
        };
        let mut z = vec![Fq::ZERO; cols];
        z[0] = Fq::ONE;
        for (c, slot) in z.iter_mut().enumerate().skip(1) {
            *slot = match c {
                9..=13 | 20..=24 | 256.. => match (c as u64 + seed) % 3 {
                    0 => Fq::ZERO,
                    1 => Fq::ONE,
                    _ => -Fq::ONE,
                },
                128..=191 => if (c as u64 + seed).is_multiple_of(2) { Fq::ZERO } else { Fq::ONE },
                _ => next_fq(),
            };
        }

        let (mut m0, mut m1, mut m2, mut m3) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for r in 0..BASE_CHUNK {
            let col = 128 + (r % pgl_arith::D);
            m0.push(Cell { row: r as u32, col: col as u32, val: Fq::ONE });
            m1.push(Cell { row: r as u32, col: 0, val: -Fq::ONE });
            m1.push(Cell { row: r as u32, col: col as u32, val: Fq::ONE });
        }

        let mut emit_row = |r: usize, ca: usize, cb: usize, cs: Option<usize>, multi: bool| {
            let a_val = if multi {
                let ca2 = 40 + ((ca + 7) % 80);
                m0.push(Cell { row: r as u32, col: ca as u32, val: Fq::ONE });
                m0.push(Cell { row: r as u32, col: ca2 as u32, val: Fq::reduce(3) });
                z[ca] + Fq::reduce(3) * z[ca2]
            } else {
                m0.push(Cell { row: r as u32, col: ca as u32, val: Fq::ONE });
                z[ca]
            };
            m1.push(Cell { row: r as u32, col: cb as u32, val: Fq::ONE });
            let b_val = z[cb];
            let s7 = if let Some(scol) = cs {
                m3.push(Cell { row: r as u32, col: scol as u32, val: Fq::ONE });
                let s = z[scol];
                let s2 = s * s;
                let s3 = s2 * s;
                s3 * s3 * s
            } else {
                Fq::ZERO
            };
            let target_c = a_val * b_val + s7;
            let cc = 40 + ((r + 13) % 80);
            m2.push(Cell { row: r as u32, col: cc as u32, val: Fq::ONE });
            m2.push(Cell { row: r as u32, col: 0, val: target_c - z[cc] });
        };

        for r in BASE_CHUNK..2 * BASE_CHUNK {
            emit_row(r, 40 + (r % 80), 40 + ((r * 3 + 5) % 80), None, r % 5 == 0);
        }
        for r in 2 * BASE_CHUNK..3 * BASE_CHUNK {
            let pair = (r / 2) % 4;
            let is_odd = r % 2 == 1;
            let want_s = matches!((pair, is_odd), (1, false) | (2, true) | (3, _));
            let cs = want_s.then_some(40 + ((r * 11 + 2) % 80));
            emit_row(r, 40 + ((r * 5 + 1) % 80), 40 + ((r * 7 + 3) % 80), cs, false);
        }
        for r in 3 * BASE_CHUNK..rows {
            let cs = (r % 3 == 0).then_some(40 + ((r * 19 + 4) % 80));
            emit_row(r, 40 + ((r * 13 + 7) % 80), 40 + ((r * 17 + 9) % 80), cs, true);
        }

        let mats = vec![m0, m1, m2, m3];
        let terms = row::terms();
        let ccs = Ccs::unpadded(rows, cols, mats.clone(), terms.clone(), state_width).unwrap();
        let setup = LaneSetup::new(ccs, layout, Profile::V1, KeySpec::Seed(SEED)).unwrap();
        (setup, mats, terms, z)
    };

    let (setup0, mats0, terms0, z0) = build(0x1234_5678_9abc_def0);
    let (setup1, mats1, terms1, z1) = build(0xfedc_ba98_7654_3210);
    assert!(setup0.power_rows().is_some(), "expected power_rows fast path");
    for setup in [&setup0, &setup1] {
        assert!(setup.rows().boolean_columns[..BASE_CHUNK / pgl_arith::D].iter().all(Option::is_some));
    }
    assert!(!setup0.lane_ranges().is_empty(), "expected uncovered lane ranges");

    let rounds = setup0.direct_fresh_rounds();
    let alpha: Vec<E> = (0..rounds).map(|i| E { re: Fq::reduce(17 + 5 * i as u64), im: Fq::reduce(29 + 7 * i as u64) }).collect();
    let challenges: Vec<E> = (0..rounds).map(|i| E { re: Fq::reduce(3 + 11 * i as u64), im: Fq::reduce(13 + 19 * i as u64) }).collect();
    let gamma = E { re: Fq::reduce(41), im: Fq::reduce(43) };
    let beta = E { re: Fq::reduce(53), im: Fq::reduce(59) };

    let inst0 = DirectFresh::new(&setup0, SecretVec::new(z0.clone())).unwrap();
    let inst1 = DirectFresh::new(&setup1, SecretVec::new(z1.clone())).unwrap();
    let mut got_polys = Vec::with_capacity(rounds);
    let mut r_idx = 0usize;
    let (rho, got_vals) = DirectFresh::batched_sumcheck(&[&inst0, &inst1], &alpha, gamma, beta, &mut |full, _tail| {
        got_polys.push(full.to_vec());
        let r = challenges[r_idx];
        r_idx += 1;
        r
    })
    .expect("optimized DirectFresh sumcheck should succeed");
    assert_eq!(rho, challenges);

    let (ref_polys, ref_vals) = reference_direct_fresh_sumcheck(
        &[
            DirectFreshRefRun { setup: &setup0, matrices: &mats0, terms: &terms0, assignment: &z0 },
            DirectFreshRefRun { setup: &setup1, matrices: &mats1, terms: &terms1, assignment: &z1 },
        ],
        &alpha,
        gamma,
        beta,
        &challenges,
    );
    assert_eq!(got_polys, ref_polys, "round evaluations must match reference across mixed s^7, chunks, lane masks, and sparse->flat");
    let got_plain: Vec<Vec<E>> = got_vals.into_iter().map(|v| v.declassify(Reason::Claims)).collect();
    assert_eq!(got_plain, ref_vals, "final evaluations must match reference");
}

#[test]
fn direct_fresh_differential_generic_gate_fallback() {
    use crate::ccs::Term;
    use crate::folding::Span;
    use crate::prover::direct::DirectFresh;
    use crate::backend::Reason;

    // Custom cubic gate `M_0 * M_1 * M_2 - M_3 = 0` (`use_power_rows = false`) across 4096 rows
    // (2 base chunks -> sparse ext rounds -> flat ext rounds) exercising all three zeroized
    // `SecretVec<BaseProduct>` / `SecretVec<RangeProduct>` generic-gate paths.
    let rows = 4096usize;
    let cols = 64usize;
    let state_width = 2usize; // pub_end = 4
    let mut spans = vec![Span::Field; cols - 1 - 2 * state_width];
    for slot in &mut spans[1..6] {
        *slot = Span::Lane; // cols 6..11 (even start, odd end)
    }
    let layout = LaneLayout::from_spans(cols, 64, 41, 2 * state_width + 1, &spans).unwrap();

    let mut z = vec![Fq::ZERO; cols];
    z[0] = Fq::ONE;
    for (c, slot) in z.iter_mut().enumerate().skip(1) {
        *slot = if (6..11).contains(&c) {
            match c % 3 { 0 => Fq::ZERO, 1 => Fq::ONE, _ => -Fq::ONE }
        } else {
            Fq::reduce((c as u64) * 97 + 13)
        };
    }

    let (mut m0, mut m1, mut m2, mut m3) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for r in 0..rows {
        let ca = 12 + (r % 50);
        let cb = 12 + ((r * 3 + 1) % 50);
        let cc = 12 + ((r * 5 + 2) % 50);
        let cd = 12 + ((r * 7 + 3) % 50);
        m0.push(Cell { row: r as u32, col: ca as u32, val: Fq::ONE });
        m1.push(Cell { row: r as u32, col: cb as u32, val: Fq::ONE });
        m2.push(Cell { row: r as u32, col: cc as u32, val: Fq::ONE });
        let prod = z[ca] * z[cb] * z[cc];
        m3.push(Cell { row: r as u32, col: cd as u32, val: Fq::ONE });
        m3.push(Cell { row: r as u32, col: 0, val: prod - z[cd] });
    }
    let mats = vec![m0, m1, m2, m3];
    let terms = vec![
        Term { coeff: Fq::ONE, mats: vec![0, 1, 2] },
        Term { coeff: -Fq::ONE, mats: vec![3] },
    ];
    let ccs = Ccs::unpadded(rows, cols, mats.clone(), terms.clone(), state_width).unwrap();
    let setup = LaneSetup::new(ccs, layout, Profile::V1, KeySpec::Seed(SEED)).unwrap();
    assert!(setup.power_rows().is_none(), "expected generic-gate fallback path");

    let rounds = setup.direct_fresh_rounds();
    let alpha: Vec<E> = (0..rounds).map(|i| E { re: Fq::reduce(5 + 3 * i as u64), im: Fq::reduce(19 + 7 * i as u64) }).collect();
    let challenges: Vec<E> = (0..rounds).map(|i| E { re: Fq::reduce(23 + 2 * i as u64), im: Fq::reduce(31 + 11 * i as u64) }).collect();
    let gamma = E { re: Fq::reduce(71), im: Fq::reduce(73) };

    let inst = DirectFresh::new(&setup, SecretVec::new(z.clone())).unwrap();
    let mut got_polys = Vec::with_capacity(rounds);
    let mut r_idx = 0usize;
    let (rho, got_vals) = DirectFresh::batched_sumcheck(&[&inst], &alpha, gamma, E::ONE, &mut |full, _tail| {
        got_polys.push(full.to_vec());
        let r = challenges[r_idx];
        r_idx += 1;
        r
    })
    .expect("generic-gate DirectFresh sumcheck should succeed");
    assert_eq!(rho, challenges);

    let (ref_polys, ref_vals) = reference_direct_fresh_sumcheck(
        &[DirectFreshRefRun { setup: &setup, matrices: &mats, terms: &terms, assignment: &z }],
        &alpha,
        gamma,
        E::ONE,
        &challenges,
    );
    assert_eq!(got_polys, ref_polys, "generic-gate round polynomials must match reference");
    let got_plain: Vec<Vec<E>> = got_vals.into_iter().map(|v| v.declassify(Reason::Claims)).collect();
    assert_eq!(got_plain, ref_vals, "generic-gate final evaluations must match reference");
}
