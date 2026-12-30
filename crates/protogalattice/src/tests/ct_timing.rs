//! A dudect-style timing test (Reparaz, Balasch, Verbauwhede 2017) on the lane prover's kernels
//! that read secret words, at v1's κ and layout on 256 columns or ring elements:
//!
//! - the commitment `commit_blinded`, κ = 17 rows over 256 ternary ring elements;
//! - the encoding `backend::claims::encode` (`encodeLaneC`) on v1's layout, 256 columns each a field value on
//!   41 lanes in column order, which runs `Secret::lane_digits` at 41 lanes twice a column;
//! - `Secret::lane_digits` at one lane, a packed lane's span, where the rest test `outside` is 1 on
//!   a random value and 0 on zero;
//! - `Secret::<Scaled>::add`, the claims' unreduced scaled sums (`backend::claims::secret_claims`), 256
//!   elements times public scalars, then `value`'s reduction;
//! - `Secret::dot`, a read of all 64 coefficients against public multipliers, as a piece's twisted
//!   read and a slot block's entry (`backend::merged::entry`) take it;
//! - the twisted reads `backend::claims::twisted_reads` on v1's layout, where every element is read by its
//!   two or three pieces, at 4 matrices (the row kind's `[A, B, C, S]`), 8 reads a column.
//!
//! Method: two classes of inputs of the same public shape, class 0 fixed (all zero) and class 1
//! random (a uniformly random assignment or witness; for commit, a random ternary witness),
//! interleaved in a random order; time each call; crop the slowest percentiles; Welch's t-test per
//! crop. The test fails when any |t| reaches 4.5 or a crop has too few samples or a nonfinite
//! statistic. Each kernel has its own count of measurements per class, chosen from its per-call
//! time. The test complements inspection of the release assembly for secret-dependent jumps
//! (open question 8 in `crates/DESIGN.md`). It times the kernels under `with_dit`, as
//! `prove_lane` and `decide_lane` run them.
//!
//! wasm32 is out of scope by threat model: only the verifier runs there, on public data, so the
//! `u128` products lowering to `__multi3` and the engine's JIT are irrelevant to secrecy.

use core::hint::black_box;
use std::time::Instant;
use std::vec::Vec;
use std::println;

use pgl_arith::{D, E, Fq, Rq};

use crate::backend::{Scaled, Secret, commit_blinded, with_dit};
use crate::ccs::{Cell, Columns};
use crate::folding::{Layout, Owners};
use crate::backend::claims::{encode, twisted_reads};
use crate::folding::commitment::{CommitKey, KeySource};
use crate::ccs::shape::Profile;

const KAPPA: usize = Profile::V1.kappa as usize;
const GOLDEN_M: usize = 256;
/// The values a `lane_digits` call takes, so that a call is several microseconds.
const DIGIT_VALUES: usize = 1024;
/// The row kind's matrices, `[A, B, C, S]`.
const MATRICES: usize = 4;
const ROUNDS_COMMIT: usize = 20_000;
const ROUNDS_READS: usize = 100_000;
const ROUNDS: usize = 1_000_000;
const CROPS: [Option<f64>; 6] = [None, Some(0.50), Some(0.75), Some(0.90), Some(0.95), Some(0.99)];
const T_MAX: f64 = 4.5;
const WARMUP_DIVISOR: usize = 10;
const BATCH: usize = 100;
const SEED: u64 = 0x7067_6c5f_6374_5f31;

#[derive(Clone, Copy)]
enum Class {
    Fixed,
    Random,
}

/// SplitMix64 (Steele, Lea, Flood 2014): public test randomness, not a secret.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn class(&mut self) -> Class {
        if self.next() & 1 == 0 { Class::Fixed } else { Class::Random }
    }
    fn fq(&mut self) -> Fq {
        loop {
            if let Some(x) = Fq::from_canonical(self.next()) {
                return x;
            }
        }
    }
    fn ternary(&mut self) -> Fq {
        Fq::from_i64((self.next() % 3) as i64 - 1)
    }
    fn rq(&mut self, coeff: impl Fn(&mut Self) -> Fq) -> Rq {
        Rq::from_coeffs(core::array::from_fn(|_| coeff(self)))
    }
}

/// Welch's running moments of one class's measurements (Welford's update).
#[derive(Clone, Copy, Default)]
struct Moments {
    n: f64,
    mean: f64,
    m2: f64,
}

impl Moments {
    fn push(&mut self, x: f64) {
        self.n += 1.0;
        let delta = x - self.mean;
        self.mean += delta / self.n;
        self.m2 += delta * (x - self.mean);
    }
    fn squared_standard_error(&self) -> f64 {
        self.m2 / (self.n - 1.0) / self.n
    }
}

fn welch_t([fixed, random]: &[Moments; 2]) -> Option<f64> {
    if fixed.n < 2.0 || random.n < 2.0 {
        return None;
    }
    let t = (fixed.mean - random.mean) / (fixed.squared_standard_error() + random.squared_standard_error()).sqrt();
    t.is_finite().then_some(t)
}

fn max_t(t: &[Option<f64>]) -> Option<f64> {
    t.iter().try_fold(0.0, |max: f64, t| t.map(|t| max.max(t.abs())))
}

struct Outcome {
    name: &'static str,
    rounds: usize,
    seconds: f64,
    warmup_median_ns: f64,
    uncropped_difference_at_threshold_ns: f64,
    t: [Option<f64>; CROPS.len()],
    counts: [[f64; 2]; CROPS.len()],
}

fn sorted_median(samples: &[f64]) -> f64 {
    samples[(samples.len() - 1) / 2].midpoint(samples[samples.len() / 2])
}

/// Inputs are built a batch at a time and then timed in a row, so the code that runs just before a timed call
/// is another timed call, whatever the classes: building a random input costs more than building
/// a zero one, and timing each call right after its own build let that cost show in the t values.
fn dudect<I, O>(name: &'static str, rounds: usize, rng: &mut SplitMix64, build: impl Fn(&mut SplitMix64, Class) -> I, run: impl Fn(&I) -> O) -> Outcome {
    let started = Instant::now();
    let mut batch = || -> Vec<(Class, f64)> {
        let inputs: Vec<(Class, I)> = (0..BATCH)
            .map(|_| {
                let class = rng.class();
                (class, build(rng, class))
            })
            .collect();
        inputs
            .iter()
            .map(|(class, input)| {
                let start = Instant::now();
                let out = black_box(run(black_box(input)));
                let ns = start.elapsed().as_nanos() as f64;
                drop(out);
                (*class, ns)
            })
            .collect()
    };

    let mut warmup: Vec<f64> = (0..(2 * rounds / WARMUP_DIVISOR).div_ceil(BATCH)).flat_map(|_| batch()).map(|(_, ns)| ns).collect();
    warmup.sort_by(f64::total_cmp);
    let thresholds = CROPS.map(|p| p.map(|p| warmup[((warmup.len() - 1) as f64 * p) as usize]));

    let mut moments = [[Moments::default(); 2]; CROPS.len()];
    for (class, ns) in (0..(2 * rounds).div_ceil(BATCH)).flat_map(|_| batch()) {
        for (crop, threshold) in moments.iter_mut().zip(&thresholds) {
            if threshold.is_none_or(|t| ns <= t) {
                crop[class as usize].push(ns);
            }
        }
    }

    let [fixed, random] = moments[0];
    Outcome {
        name,
        rounds,
        seconds: started.elapsed().as_secs_f64(),
        warmup_median_ns: sorted_median(&warmup),
        uncropped_difference_at_threshold_ns: T_MAX * (fixed.squared_standard_error() + random.squared_standard_error()).sqrt(),
        t: moments.map(|crop| welch_t(&crop)),
        counts: moments.map(|crop| crop.map(|m| m.n)),
    }
}

#[test]
#[ignore = "timing: run in release on a quiet machine (see the module docs)"]
fn ct_timing_lane_prover() {
    let mut rng = SplitMix64(SEED);

    let key = CommitKey::new(KAPPA, GOLDEN_M, KeySource::Explicit((0..KAPPA * GOLDEN_M).map(|_| rng.rq(SplitMix64::fq)).collect())).unwrap();
    let layout = Layout::from_spans(GOLDEN_M, GOLDEN_M, 41, GOLDEN_M, &[]).unwrap();
    let owners = Owners::new(&layout);
    // A cell in each matrix at every column but the constant one, so every column is read, and the
    // reads' public factors `g_{i,b}` and slack `u₀`.
    let private: Vec<Vec<Cell>> = (0..MATRICES).map(|_| (1..GOLDEN_M as u32).map(|c| Cell { row: c, col: c, val: Fq::ONE }).collect()).collect();
    let columns = Columns::new(&private, GOLDEN_M);
    let g: Vec<[Rq; 2]> = (0..2 * MATRICES).map(|_| [rng.rq(SplitMix64::fq), rng.rq(SplitMix64::fq)]).collect();
    let u0 = rng.rq(SplitMix64::fq);
    let scalars: Vec<Fq> = (0..GOLDEN_M).map(|_| rng.fq()).collect();
    let multipliers: Vec<E> = (0..D).map(|_| E { re: rng.fq(), im: rng.fq() }).collect();

    let values = |n: usize| {
        move |rng: &mut SplitMix64, class| -> Vec<Secret<Fq>> {
            match class {
                Class::Fixed => std::vec![Secret::new(Fq::ZERO); n],
                Class::Random => (0..n).map(|_| Secret::new(rng.fq())).collect(),
            }
        }
    };
    let elements = |rng: &mut SplitMix64, class| -> Vec<Secret<Rq>> {
        match class {
            Class::Fixed => std::vec![Secret::new(Rq::ZERO); GOLDEN_M],
            Class::Random => (0..GOLDEN_M).map(|_| Secret::new(rng.rq(SplitMix64::fq))).collect(),
        }
    };

    let outcomes = with_dit(|| [
        dudect(
            "commit_blinded (κ = 17, m = 256)",
            ROUNDS_COMMIT,
            &mut rng,
            |rng, class| -> Vec<Secret<Rq>> {
                match class {
                    Class::Fixed => std::vec![Secret::new(Rq::ZERO); GOLDEN_M],
                    Class::Random => (0..GOLDEN_M).map(|_| Secret::new(rng.rq(SplitMix64::ternary))).collect(),
                }
            },
            |w| commit_blinded(&key, 1, key.m(), |j| w[j]),
        ),
        dudect("lane::encode (256 columns of 41 digits)", ROUNDS, &mut rng, values(GOLDEN_M), |z| black_box(encode(&layout, &owners, z, GOLDEN_M, 1))),
        dudect("Secret::lane_digits (1024 values, 1 lane)", ROUNDS, &mut rng, values(DIGIT_VALUES), |z| z.iter().for_each(|x| _ = black_box(x.lane_digits(1)))),
        dudect("Secret::<Scaled>::add, then value (256 elements)", ROUNDS, &mut rng, elements, |w| {
            let mut sum = Secret::new(Scaled::default());
            for (c, x) in scalars.iter().zip(w) {
                sum.add(*c, x);
            }
            sum.value()
        }),
        dudect("Secret::dot (256 elements, 64 coefficients)", ROUNDS, &mut rng, elements, |w| w.iter().for_each(|x| _ = black_box(x.dot(0, &multipliers)))),
        dudect("lane::twisted_reads (256 columns by pieces, 8 reads)", ROUNDS_READS, &mut rng, elements, |w| {
            twisted_reads(&layout, &owners, &private, &columns, &g, &u0, w, GOLDEN_M, 1)
        }),
    ]);
    check(&outcomes);
}

#[cfg(all(feature = "cuda", target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
#[test]
#[ignore = "timing: run in release on a quiet machine with an NVIDIA GPU (see the module docs)"]
fn ct_timing_cuda() {
    use akita_cuda::{Cuda, RingProducts, Rings, Source};
    use pgl_arith::rq::evaluations::POWERS;

    const RINGS: usize = RingProducts::COLUMNS;
    const PRODUCT_SLOTS: usize = 2 * (D - 1);
    let mut rng = SplitMix64(SEED);
    if !super::host_has_an_nvidia_gpu() {
        return;
    }
    let cuda = Cuda::open().unwrap();
    let products = RingProducts::new(cuda, &POWERS).unwrap();
    let key: Vec<u64> = (0..KAPPA * RINGS * D).map(|_| rng.fq().get()).collect();
    let key = Source::new(cuda, &key).unwrap();
    let witness = |rng: &mut SplitMix64, class| {
        let words: Vec<u64> = match class {
            Class::Fixed => std::vec![0; RINGS * D],
            Class::Random => (0..RINGS * D).map(|_| rng.ternary().get()).collect(),
        };
        Rings::from_words(cuda, &words).unwrap()
    };
    check(&[dudect("RingProducts::commit (κ = 17, m = 4096)", ROUNDS_COMMIT, &mut rng, witness, |w| {
        let mut sums = std::vec![0; KAPPA * PRODUCT_SLOTS];
        products.commit(&key, RINGS, w, &mut sums).unwrap();
        sums
    })]);
}

fn report(outcome: &Outcome, [first, second]: [&str; 2]) {
    println!(
        "{}: {} measurements per class (average) in {:.2} s, warm-up median {:.1} ns per call, uncropped mean difference at |t| = {T_MAX}: {:.1} ns",
        outcome.name, outcome.rounds, outcome.seconds, outcome.warmup_median_ns, outcome.uncropped_difference_at_threshold_ns
    );
    for ((p, t), [a, b]) in CROPS.iter().zip(&outcome.t).zip(&outcome.counts) {
        let crop = p.map_or("none".into(), |p| std::format!("{:.0}", p * 100.0));
        let statistic = t.map_or("inconclusive".into(), |t| std::format!("t = {t:+.3}"));
        println!("  crop {crop:>4}: {statistic}, samples {first} {a:.0}, {second} {b:.0}");
    }
}

fn check(outcomes: &[Outcome]) {
    for outcome in outcomes {
        report(outcome, ["fixed", "random"]);
    }
    let worst = outcomes.iter().map(|o| {
        max_t(&o.t).expect("inconclusive timing test: every crop needs at least two samples per class and a finite t statistic")
    }).fold(0.0, f64::max);
    assert!(worst < T_MAX, "observed max |t| = {worst:.3} reached the threshold of {T_MAX}");
}

#[test]
#[ignore = "timing: report only, run in release"]
fn identical_sort_control() {
    let input: [usize; 256] = core::array::from_fn(|i| i * 73 % 256);
    let outcome = dudect("identical_sort_control", 100_000, &mut SplitMix64(SEED), |_, _| input, |values| {
        let mut sorted = *values;
        sorted.sort_unstable();
        sorted
    });
    report(&outcome, ["A", "B"]);
    match max_t(&outcome.t) {
        Some(t) => {
            let relation = if t < T_MAX { "below" } else { "at or above" };
            println!("  control (report only): max |t| = {t} is {relation} the threshold of {T_MAX}");
        }
        None => println!("  control (report only): inconclusive"),
    }
}

#[test]
fn warmup_median_preserves_half_nanoseconds() {
    assert_eq!(sorted_median(&[1.0, 3.0, 4.0, 9.0]), 3.5);
    assert_eq!(sorted_median(&[1.0, 3.0, 9.0]), 3.0);
}

#[test]
fn incomplete_crops_cannot_pass() {
    let mut populated = Moments::default();
    for x in [1.0, 2.0, 3.0] {
        populated.push(x);
    }
    let good = welch_t(&[populated; 2]);
    assert_eq!(max_t(&[good]), Some(0.0));
    let mut sparse = Moments::default();
    for _ in 0..2 {
        for pair in [[sparse, populated], [populated, sparse]] {
            let bad = welch_t(&pair);
            assert_eq!(bad, None);
            assert_eq!(max_t(&[good, bad]), None);
            assert_eq!(max_t(&[bad, good]), None);
        }
        sparse.push(1.0);
    }
}

#[test]
fn zero_variance_crops_are_inconclusive() {
    let mut a = Moments::default();
    let mut b = Moments::default();
    for _ in 0..3 {
        a.push(1.0);
        b.push(2.0);
    }
    assert_eq!(welch_t(&[a, a]), None);
    assert_eq!(welch_t(&[a, b]), None);
}

#[test]
fn finite_welch_statistic_is_preserved() {
    let mut a = Moments::default();
    let mut b = Moments::default();
    for x in [1.0, 2.0, 3.0] {
        a.push(x);
        b.push(x + 2.0);
    }
    let t = welch_t(&[a, b]).unwrap();
    assert!((t + 6.0_f64.sqrt()).abs() < 1e-12);
    assert_eq!(max_t(&[Some(t), Some(0.0)]), Some(t.abs()));
}
