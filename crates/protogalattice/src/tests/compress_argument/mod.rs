//! Tests of DR-028's argument for the runs' claims on the lane cube (`compress`; DR-030, unit H6d;
//! DR-033, item 6).
//!
//! The tests prove synthetic runs on toy relations under the tests' key of 512 blocks: a random CCS
//! on the lane cube of `2^6` ring elements, so `2^12` rows, and `2^6` columns with public cells, on a
//! random layout whose columns cross elements and share them. A run of `n ≥ 2` steps has a random
//! witness within its bound and an accumulator that it satisfies, and every run has a last fresh
//! instance in its relation: the CCS's linear matrix has cells in column 0 that make every row hold
//! on the toy's assignment. Honest arguments of one to four runs verify, a run of one step among
//! them, and every change is refused: each field of the proof, each fresh sum-check, each named
//! value, the run's accumulator, its fresh instance, its steps, the key, the runs' order, and the
//! transcript's order. The error is `Implementation/Folding/Lane/Computation/CompressError.lean`'s,
//! and the runs at v1 are `compress_final`'s.

mod binding_vectors;
mod changed_proofs;
mod changed_statements;
mod cheating_provers;
mod claim_values;
mod claims_vectors;
mod commitments;
mod honest_arguments;
mod lookup_vectors;
mod soundness_error;
mod sumcheck_rounds;
mod transcript;
mod weights;

use std::boxed::Box;
use std::sync::OnceLock;
use std::vec;
use std::vec::Vec;

use pgl_arith::{D, E, Fq, Rq};

use super::compress::small_key;
use crate::support::backend::{self, Assignment, Backend, Cpu, ResidentWitness, Secret, SecretVec};
use crate::circuit::ccs::{Ccs, Cell, row};
use crate::compress::akita::SCHEDULES;
use crate::compress::key::SEED;
use crate::compress::layout::Layout;
use crate::compress::transcript::{Counts, Statement};
use crate::compress::verifier::{Draws, commitments, draws};
use crate::compress::{self, CompressError, Proof, ProverKey, Run, RunWitness, VerificationKey, claim, layout_for as layout_of};
use crate::folding::{LaneAccInstance, LaneFresh, LaneGenerators, LaneSetup, Layout as LaneLayout, claims, ell2, equation};
use crate::support::commitment::{KeySpec, commit as commit_rows};
use crate::circuit::ccs::shape::Profile;

/// SplitMix64: the tests' deterministic randomness.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn fq(&mut self) -> Fq {
        Fq::reduce(self.next())
    }
    fn e(&mut self) -> E {
        E { re: self.fq(), im: self.fq() }
    }
    fn es(&mut self, count: usize) -> Vec<E> {
        (0..count).map(|_| self.e()).collect()
    }
    fn rq(&mut self) -> Rq {
        Rq::from_coeffs(core::array::from_fn(|_| self.fq()))
    }
    /// A value of `[−bound, bound]`.
    fn small(&mut self, bound: u64) -> Fq {
        Fq::from_i64((self.next() % (2 * bound + 1)) as i64 - bound as i64)
    }
    fn below(&mut self, n: usize) -> u32 {
        (self.next() % n as u64) as u32
    }
}

/// The toy relations' ring elements, `2^6`, so `2^12` rows on the lane cube, and `2^6` columns.
/// A claim's witness is `2^12` cells, and three runs' six fit the tests' Akita row of `W` and `V`
/// of 16 variables.
const ELEMENTS: usize = 1 << 6;
const COLUMNS: usize = 1 << 6;
/// The digits of a toy column, which hold `|z_c| ≤ (3^20 − 1) / 2`.
const DIGITS: usize = 20;

/// A layout of the toy columns on the lanes of the toy elements: every lane in a random order, and
/// column `c > 0` takes the next 20, so a column crosses elements and an element holds several
/// columns' digits at any coefficient.
fn toy_layout(rng: &mut Rng) -> LaneLayout {
    let mut lanes: Vec<(u32, u32)> = (0..ELEMENTS as u32).flat_map(|k| (0..D as u32).map(move |t| (k, t))).collect();
    for at in (1..lanes.len()).rev() {
        lanes.swap(at, (rng.next() % (at as u64 + 1)) as usize);
    }
    let mut spans = vec![Vec::new()];
    spans.extend(lanes.chunks(DIGITS).take(COLUMNS - 1).map(<[_]>::to_vec));
    LaneLayout::new(ELEMENTS, &spans).expect("a toy layout")
}

/// A random CCS on the lane cube with v1's row, state width 2, so that columns 1 to 4 are public,
/// and cells in column 0, which reads `u`, under κ = 17, with an assignment that satisfies it: `1`
/// at column 0 and small values elsewhere. The row's linear matrix, alone in its term, takes a cell
/// in column 0 on every row that makes the row hold on the assignment.
fn toy_setup(seed: u64, key_seed: [u8; 32]) -> (LaneSetup, Vec<Fq>) {
    let mut rng = Rng(seed);
    let rows = ELEMENTS * D;
    let terms = row::terms();
    let alone = |l: u32| terms.iter().filter(|term| term.mats.contains(&l)).count() == 1;
    let (linear, coefficient) = terms.iter().find_map(|term| (term.mats.len() == 1 && alone(term.mats[0])).then_some((term.mats[0] as usize, term.coeff))).expect("the row's linear matrix");
    let z: Vec<Fq> = (0..COLUMNS).map(|c| if c == 0 { Fq::ONE } else { rng.small(1000) }).collect();
    let mut matrices: Vec<Vec<Cell>> = (0..row::MATRICES)
        .map(|m| {
            let mut cells: Vec<Cell> = (0..3 * rows)
                .map(|_| {
                    let col = if m == linear { 1 + rng.below(COLUMNS - 1) } else { rng.below(COLUMNS) };
                    Cell { row: rng.below(rows), col, val: rng.fq() }
                })
                .collect();
            if m != linear {
                cells.extend((0..4).map(|row| Cell { row: row * 997, col: 0, val: rng.fq() }));
            }
            cells
        })
        .collect();
    let products: Vec<Vec<Fq>> = matrices
        .iter()
        .map(|cells| {
            let mut product = vec![Fq::ZERO; rows];
            for cell in cells {
                product[cell.row as usize] += cell.val * z[cell.col as usize];
            }
            product
        })
        .collect();
    let inverse = coefficient.inv();
    for (y, &partial) in products[linear].iter().enumerate() {
        let others = terms.iter().filter(|term| term.mats != [linear as u32]).fold(Fq::ZERO, |sum, term| sum + term.coeff * term.mats.iter().fold(Fq::ONE, |product, &l| product * products[l as usize][y]));
        matrices[linear].push(Cell { row: y as u32, col: 0, val: -(others * inverse) - partial });
    }
    let ccs = Ccs::unpadded(rows, COLUMNS, matrices, terms, 2).expect("a toy CCS on the lane cube");
    (LaneSetup::new(ccs, toy_layout(&mut rng), Profile::V1, KeySpec::Seed(key_seed)).expect("a toy setup"), z)
}

/// An accumulator of `setup`'s shape that `witness` satisfies: `cm = A w`, random generators,
/// `Ŷ`, `β` and `u`, and `e` the stacked equation's value on the witness's claims at `r`.
fn satisfied(setup: &LaneSetup, witness: &[Rq], rng: &mut Rng) -> LaneAccInstance {
    let shape = setup.verifier_key().shape();
    let r = rng.es(shape.ell());
    let generators = LaneGenerators::new(rng.es(ell2(shape)), rng.e(), (0..shape.s()).map(|_| core::array::from_fn(|_| rng.e())).collect());
    let (y, beta, u) = (vec![rng.rq(), rng.rq()], vec![rng.rq()], rng.rq());
    let at = |j: usize| witness.get(j).copied().unwrap_or(Rq::ZERO);
    let cm = commit_rows(setup.key(), at);
    let open = LaneAccInstance::new(cm.clone(), r.clone(), generators.clone(), y.clone(), beta.clone(), Rq::ZERO, u);
    let e = equation(&open, &claims(setup, &u, at, &r, 1));
    LaneAccInstance::new(cm, r, generators, y, beta, e, u)
}

/// A random witness within `bound`, with the table's two ends in it.
fn witness_within(bound: u64, rng: &mut Rng) -> Vec<Rq> {
    let mut witness: Vec<Rq> = (0..ELEMENTS).map(|_| Rq::from_coeffs(core::array::from_fn(|_| rng.small(bound)))).collect();
    witness[1] = Rq::constant(Fq::reduce(bound));
    witness[2] = Rq::constant(-Fq::reduce(bound));
    witness
}

fn assignment(z: &[Fq]) -> Assignment {
    SecretVec::from_secrets(z.iter().map(|&value| Secret::new(value)).collect())
}

/// A toy run's `U_n` witness resident in the CPU backend and the claims its run carried.
type Held = (Box<dyn ResidentWitness>, Vec<Secret<Rq>>);

/// `witness` resident in the CPU backend, as a run's state holds it.
fn resident(witness: &[Rq]) -> Box<dyn ResidentWitness> {
    backend::upload(&Cpu::default(), SecretVec::from_secrets(witness.iter().map(|&element| Secret::new(element)).collect())).expect("the CPU takes the witness")
}

/// A toy run of `steps` steps: `U_n` and its witness, `u_⊥` with none after one step, and its last
/// fresh instance's assignment, commitment and public state.
struct Toy {
    setup: usize,
    steps: u32,
    running: LaneAccInstance,
    witness: Vec<Rq>,
    z: Vec<Fq>,
    fresh: Vec<Rq>,
    state: Vec<Fq>,
}

/// Two toy relations and four runs: of the first after 2 steps, of the second after 3, of the
/// first again after 4, and of the second after 1, so two runs share a circuit, the bounds are
/// 128, 256 and 384, and the last run has no running claim.
struct Fixture {
    setups: Vec<LaneSetup>,
    toys: Vec<Toy>,
}

fn fixture() -> &'static Fixture {
    static FIXTURE: OnceLock<Fixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let (setups, assignments): (Vec<LaneSetup>, Vec<Vec<Fq>>) = [toy_setup(1, SEED), toy_setup(2, SEED)].into_iter().unzip();
        let mut rng = Rng(3);
        let toys = [(0, 2), (1, 3), (0, 4), (1, 1)].into_iter().map(|(setup, steps)| toy(&setups[setup], setup, &assignments[setup], steps, &mut rng)).collect();
        Fixture { setups, toys }
    })
}

fn toy(setup: &LaneSetup, index: usize, z: &[Fq], steps: u32, rng: &mut Rng) -> Toy {
    let shape = setup.verifier_key().shape();
    let (running, witness) = match steps {
        1 => (LaneAccInstance::zero(shape), Vec::new()),
        _ => {
            let witness = witness_within(shape.norm_bound(steps - 1), rng);
            (satisfied(setup, &witness, rng), witness)
        }
    };
    let cpu = Cpu::default();
    let (instance, fresh) = LaneFresh::new(setup, &cpu, assignment(z)).expect("the toy's last fresh instance");
    Toy { setup: index, steps, running, witness, z: z.to_vec(), fresh: fresh.elements().to_vec(), state: instance.public().to_vec() }
}

impl Fixture {
    fn run(&self, toy: usize) -> Run<'_> {
        let toy = &self.toys[toy];
        Run::of_setup(&self.setups[toy.setup], toy.steps, &toy.running, &toy.fresh, &toy.state).expect("a run")
    }
    fn runs(&self, which: &[usize]) -> Vec<Run<'_>> {
        which.iter().map(|&toy| self.run(toy)).collect()
    }
    /// Toy `toy`'s last fresh instance.
    fn fresh<'a>(&'a self, toy: usize, backend: &'a dyn Backend) -> LaneFresh<'a> {
        let toy = &self.toys[toy];
        let (instance, _) = LaneFresh::new(&self.setups[toy.setup], backend, assignment(&toy.z)).expect("the last fresh instance");
        instance
    }
    /// The claims `X_l(u, w)` at `U_n`'s point that toy `toy`'s run carried.
    fn carried(&self, toy: usize) -> Vec<Secret<Rq>> {
        let toy = &self.toys[toy];
        let witness = &toy.witness;
        claims(&self.setups[toy.setup], toy.running.u(), |j| witness.get(j).copied().unwrap_or(Rq::ZERO), toy.running.r(), 1).into_iter().map(Secret::new).collect()
    }
}

/// The argument for the toys `which` of the runs `runs`, under `key`, with each toy's witnesses:
/// `U_n`'s and the claims its run carried, and its last fresh instance's.
fn prove_runs(key: &ProverKey, runs: &[Run<'_>], which: &[usize]) -> Result<Proof, CompressError> {
    prove_runs_on(&Cpu::default(), key, runs, which)
}

fn prove_runs_on(backend: &dyn Backend, key: &ProverKey, runs: &[Run<'_>], which: &[usize]) -> Result<Proof, CompressError> {
    let f = fixture();
    let fresh: Vec<LaneFresh<'_>> = which.iter().map(|&toy| f.fresh(toy, backend)).collect();
    let held: Vec<Held> = which.iter().map(|&toy| (resident(&f.toys[toy].witness), f.carried(toy))).collect();
    let witnesses: Vec<RunWitness<'_>> = which
        .iter()
        .zip(fresh)
        .zip(&held)
        .map(|((&toy, instance), (witness, carried))| RunWitness { running: (f.toys[toy].steps >= 2).then(|| (&**witness, &carried[..])), instance })
        .collect();
    compress::prove(key, runs, witnesses)
}

fn prove(which: &[usize]) -> Result<Proof, CompressError> {
    prove_runs(small_key(), &fixture().runs(which), which)
}

/// The tests' pinned key of 512 blocks, as a verifier holds it.
fn pinned() -> &'static VerificationKey {
    static KEY: OnceLock<VerificationKey> = OnceLock::new();
    KEY.get_or_init(|| VerificationKey::from_bytes(SCHEDULES[0].key).expect("the tests' pinned key"))
}

/// The verifier under the tests' pinned key: `compress::verify` refuses a key of 512 blocks.
fn accepts(runs: &[Run<'_>], proof: &Proof) -> Result<(), CompressError> {
    compress::verifier::verify(pinned(), runs, proof)
}

/// The honest argument of runs 0 and 1.
pub(super) fn honest() -> &'static Proof {
    static HONEST: OnceLock<Proof> = OnceLock::new();
    HONEST.get_or_init(|| prove(&[0, 1]).expect("an honest proof"))
}

/// The layout of `runs` and the verifier's draws on `proof`.
fn replayed(runs: &[Run<'_>], proof: &Proof) -> (Layout, Counts, Draws) {
    let layout = layout_of(runs, pinned()).expect("a layout");
    let counts = compress::counts(runs, &layout, commitments(pinned(), &layout).expect("the lengths"));
    let words: Vec<Vec<Fq>> = runs.iter().map(claim::run_words).collect();
    let key = pinned().to_bytes();
    let drawn = draws(&Statement { key: &key, runs: &words }, counts.clone(), proof).expect("a replay");
    (layout, counts, drawn)
}
