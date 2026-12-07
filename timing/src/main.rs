//! Timing probes for the two dudect kernels that protogalattice's public API reaches
//! (`crates/DESIGN.md`, open question 8): how the time of a call depends on its secret inputs, with
//! Apple's DIT bit (data-independent timing) clear and set. The lane prover's crate-private kernels,
//! the scaled sums, `Secret::dot` and the twisted reads, are timed by
//! `crates/protogalattice/src/tests/ct_timing.rs` alone.
//!
//! Each probe is a dudect run, the method of `crates/protogalattice/src/tests/ct_timing.rs`. Class
//! 1 is random. Their order is random, and inputs are built a batch ahead of their timed calls.
//! Class 0 is, by mode:
//!
//! - `all`, `commit`, `encode`: random with `k` of the call's entries zero, at random positions.
//! - `density`: for `commit`, coefficients each nonzero with a given probability, either ±1 (67%
//!   is a uniform ternary witness) or +1 only; for `encode`, values below `2^bits` (64 bits is
//!   uniform in `F_q`, and 1 bit is a boolean witness).
//! - `witness`: one kind of assignment against another (`WITNESS`). `encode` times the digits of
//!   the assignment, and `commit` times one row of the commitment to those digits, computed on
//!   `Secret` values as `setup::commit` computes it.
//! - `full`: `FULL`'s assignments, through the whole commitment at v1's κ = 17 rows, computed a
//!   row at a time and an entry at a time as `setup::commit` does (a fourth argument, `rows` or
//!   `entries`, picks one), or `blinded`: an entry at a time on `w + r` minus on `r`, for a random
//!   `r` (the commitment is linear), with the plain row-order commitment beside it as a control.
//!
//! `PGL_DIT=on` or `off` runs one DIT setting, and `PGL_QOS=interactive` or `background` sets the
//! thread's macOS QoS class, which steers it to performance or efficiency cores.
//!
//! The kernels:
//!
//! - `commit`: one row of `setup::commit`, `Σ_j A_j · w_j` over 256 ternary ring elements with
//!   `Rq`'s product (`Rq::mul_acc`), against a random public row.
//! - `encode`: `Secret::lane_digits` of 256 field elements at v1's 41 lanes a column, the work of
//!   `lane::encode` (`encodeLaneC`) on v1's layout.
//!
//! On a quiet machine, from `timing/`:
//!
//! ```text
//! cargo run --release -- [all|commit|encode|density|witness|full] [rounds per class] [entries per call, default 256]
//! ```
//!
//! Each line gives the kernel, class 0, DIT, the uncropped t, the largest |t| over the crops, and the
//! mean time of class 0 minus class 1 with its standard error. Each crop also reports its sample
//! counts. An inconclusive crop makes the process exit unsuccessfully. CPUs without DIT support
//! run only the baseline measurements, without accessing the DIT register.

use std::hint::black_box;
use std::time::Instant;

use pgl_arith::{Fq, Rq};
use protogalattice::Secret;

const M: usize = 256;
const CROPS: [Option<f64>; 6] = [None, Some(0.50), Some(0.75), Some(0.90), Some(0.95), Some(0.99)];
const WARMUP_DIVISOR: usize = 10;
const BATCH: usize = 100;
const SEED: u64 = 0x7067_6c5f_6374_5f32;

/// The calling thread's macOS quality-of-service class, which steers it to performance cores
/// (`interactive`) or efficiency cores (`background`).
#[cfg(target_os = "macos")]
fn set_qos(name: &str) {
    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
    }
    let class = match name {
        "interactive" => 0x21,
        "background" => 0x09,
        _ => panic!("PGL_QOS is interactive or background"),
    };
    assert_eq!(unsafe { pthread_set_qos_class_self_np(class, 0) }, 0, "the QoS class is set");
}

#[cfg(not(target_os = "macos"))]
fn set_qos(_: &str) {
    panic!("PGL_QOS needs macOS");
}

fn dit_supported() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("dit")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// DIT is PSTATE bit 24, at system register `S3_3_C4_C2_5`. It holds for the calling thread.
#[cfg(target_arch = "aarch64")]
fn set_dit(on: bool) -> bool {
    if !dit_supported() {
        assert!(!on, "DIT is not supported by this CPU");
        return false;
    }
    let value: u64 = (on as u64) << 24;
    let read: u64;
    unsafe {
        core::arch::asm!("msr S3_3_C4_C2_5, {0}", in(reg) value);
        core::arch::asm!("mrs {0}, S3_3_C4_C2_5", out(reg) read);
    }
    (read >> 24) & 1 == 1
}

#[cfg(not(target_arch = "aarch64"))]
fn set_dit(on: bool) -> bool {
    assert!(!on, "DIT is an aarch64 feature");
    false
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn fq(&mut self) -> Fq {
        loop {
            if let Some(x) = Fq::from_canonical(self.next()) {
                return x;
            }
        }
    }
    fn rq(&mut self, coeff: impl Fn(&mut Self) -> Fq) -> Rq {
        Rq::from_coeffs(core::array::from_fn(|_| coeff(self)))
    }
    fn ternary(&mut self) -> Fq {
        Fq::from_i64((self.next() % 3) as i64 - 1)
    }
    fn sparse(&mut self, percent: u64, signs: bool) -> Fq {
        let one = if signs && self.next() & 1 == 1 { -1 } else { 1 };
        if self.next() % 100 < percent { Fq::from_i64(one) } else { Fq::ZERO }
    }
    fn fq_below_bits(&mut self, bits: u32) -> Fq {
        if bits >= 64 { self.fq() } else { Fq::from_canonical(self.next() & ((1u64 << bits) - 1)).expect("below 2^63 < q") }
    }
    fn zero_positions(&mut self, n: usize, k: usize) -> Vec<bool> {
        let mut order: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            order.swap(i, (self.next() % (i as u64 + 1)) as usize);
        }
        let mut zero = std::vec![false; n];
        order[..k].iter().for_each(|&i| zero[i] = true);
        zero
    }
}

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

fn welch_t([a, b]: &[Moments; 2]) -> Option<f64> {
    if a.n < 2.0 || b.n < 2.0 {
        return None;
    }
    let t = (a.mean - b.mean) / (a.squared_standard_error() + b.squared_standard_error()).sqrt();
    t.is_finite().then_some(t)
}

fn max_t(t: &[Option<f64>]) -> Option<f64> {
    t.iter().try_fold(0.0, |max: f64, t| t.map(|t| max.max(t.abs())))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Probe,
    Random,
}

struct Outcome {
    median_ns: f64,
    t: [Option<f64>; CROPS.len()],
    counts: [[f64; 2]; CROPS.len()],
    diff_ns: f64,
    se_ns: f64,
}

fn dudect<I, O>(rounds: usize, rng: &mut SplitMix64, build: impl Fn(&mut SplitMix64, Class) -> I, run: impl Fn(&I) -> O) -> Outcome {
    let mut batch = || -> Vec<(usize, f64)> {
        let inputs: Vec<(usize, I)> = (0..BATCH)
            .map(|_| {
                let class = (rng.next() & 1) as usize;
                (class, build(rng, if class == 0 { Class::Probe } else { Class::Random }))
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
                crop[class].push(ns);
            }
        }
    }
    let [probe, random] = moments[0];
    Outcome {
        median_ns: warmup[warmup.len() / 2],
        t: moments.map(|crop| welch_t(&crop)),
        counts: moments.map(|crop| crop.map(|m| m.n)),
        diff_ns: probe.mean - random.mean,
        se_ns: (probe.squared_standard_error() + random.squared_standard_error()).sqrt(),
    }
}

/// An assignment of a step's secret values `z`.
#[derive(Clone, Copy)]
enum Assignment {
    Random,
    /// Each value 1 with this probability in percent, else 0.
    Boolean(u64),
    /// One value 1 at a random position, every other 0.
    OneHot,
    /// One value 1 at this position, every other 0.
    OneHotAt(usize),
    Zero,
}

impl Assignment {
    fn sample(self, rng: &mut SplitMix64, n: usize) -> Vec<Secret<Fq>> {
        let hot = match self {
            Assignment::OneHot => (rng.next() % n as u64) as usize,
            Assignment::OneHotAt(i) => i,
            _ => usize::MAX,
        };
        (0..n)
            .map(|j| {
                Secret::new(match self {
                    Assignment::Random => rng.fq(),
                    Assignment::Boolean(percent) => if rng.next() % 100 < percent { Fq::ONE } else { Fq::ZERO },
                    Assignment::OneHot | Assignment::OneHotAt(_) => if j == hot { Fq::ONE } else { Fq::ZERO },
                    Assignment::Zero => Fq::ZERO,
                })
            })
            .collect()
    }

    fn label(self) -> String {
        match self {
            Assignment::Random => "random".into(),
            Assignment::Boolean(percent) => std::format!("bool {percent}%"),
            Assignment::OneHot => "one-hot".into(),
            Assignment::OneHotAt(i) => std::format!("one-hot@{i}"),
            Assignment::Zero => "zero".into(),
        }
    }
}

/// Class 0 against class 1 in `witness` mode.
const WITNESS: [(Assignment, Assignment); 8] = [
    (Assignment::Random, Assignment::Random),
    (Assignment::Boolean(50), Assignment::Random),
    (Assignment::Boolean(2), Assignment::Random),
    (Assignment::OneHot, Assignment::Random),
    (Assignment::OneHot, Assignment::Boolean(50)),
    (Assignment::Boolean(2), Assignment::Boolean(50)),
    (Assignment::OneHotAt(1), Assignment::OneHot),
    (Assignment::Zero, Assignment::Random),
];

/// Class 0 against class 1 in `full` mode.
const FULL: [(Assignment, Assignment); 3] = [
    (Assignment::Random, Assignment::Random),
    (Assignment::OneHot, Assignment::Random),
    (Assignment::Zero, Assignment::Random),
];
const KAPPA: usize = protogalattice::Profile::V1.kappa as usize;
/// v1's lanes a field value (`spanLayoutC ℓz (2^19) 64 41`).
const DIGITS: usize = 41;

fn main() -> Result<(), &'static str> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let which = args.first().map_or("all", String::as_str);
    let rounds = args.get(1).map(|r| r.parse::<usize>().expect("rounds is a count"));
    let n = args.get(2).map_or(M, |n| n.parse::<usize>().expect("entries is a count"));
    let order = args.get(3).map_or("both", String::as_str);
    let mut zeros = std::vec![0, 1, n.div_ceil(10), n / 2, n];
    zeros.sort();
    zeros.dedup();
    let has_dit = dit_supported();
    let dits: &[bool] = match (has_dit, std::env::var("PGL_DIT").as_deref()) {
        (true, Ok("on")) => &[true],
        (_, Ok("off")) => &[false],
        (true, _) => &[false, true],
        (false, _) => &[false],
    };
    if let Ok(qos) = std::env::var("PGL_QOS") {
        set_qos(&qos);
        println!("QoS class {qos}");
    }
    if !has_dit {
        println!("DIT is unavailable; running baseline measurements only");
    }
    let mut rng = SplitMix64(SEED);
    let row: Vec<Rq> = (0..n).map(|_| rng.rq(SplitMix64::fq)).collect();
    let commit = |w: &Vec<Rq>| row.iter().zip(w).fold(Rq::ZERO, |acc, (a, wj)| acc + *a * *wj);
    let encode = |z: &Vec<Secret<Fq>>| z.iter().for_each(|zb| _ = black_box(zb.lane_digits(DIGITS)));
    let commit_rounds = rounds.unwrap_or(100_000);
    let encode_rounds = rounds.unwrap_or(300_000);
    let mut conclusive = true;

    for &dit in dits {
        assert_eq!(set_dit(dit), dit, "DIT reads back as written");
        if which == "full" {
            let key: Vec<Vec<Rq>> = (0..KAPPA).map(|_| (0..n).map(|_| rng.rq(SplitMix64::fq)).collect()).collect();
            let digits = |z: Vec<Secret<Fq>>| z.iter().map(|zb| Secret::<Rq>::from_coeffs(zb.lane_digits(DIGITS).0)).collect::<Vec<Secret<Rq>>>();
            let by_rows = |w: &Vec<Secret<Rq>>| {
                key.iter().map(|row| row.iter().zip(w).fold(Secret::new(Rq::ZERO), |acc, (a, wj)| acc + Secret::from(*a) * *wj)).collect::<Vec<Secret<Rq>>>()
            };
            let by_entries = |w: &Vec<Secret<Rq>>| {
                let mut out = std::vec![Secret::new(Rq::ZERO); KAPPA];
                for (j, wj) in w.iter().enumerate() {
                    for (o, row) in out.iter_mut().zip(&key) {
                        *o = *o + Secret::from(row[j]) * *wj;
                    }
                }
                out
            };
            for (probe, reference) in FULL {
                let label = std::format!("{} vs {}", probe.label(), reference.label());
                let pick = move |rng: &mut SplitMix64, class| match class {
                    Class::Probe => probe.sample(rng, n),
                    Class::Random => reference.sample(rng, n),
                };
                let rounds = rounds.unwrap_or(20_000);
                if order != "entries" {
                    conclusive &= report("rows", &label, dit, &dudect(rounds, &mut rng, |rng, class| digits(pick(rng, class)), by_rows));
                }
                if order == "entries" || order == "both" {
                    conclusive &= report("entries", &label, dit, &dudect(rounds, &mut rng, |rng, class| digits(pick(rng, class)), by_entries));
                }
                if order == "blinded" {
                    let build = |rng: &mut SplitMix64, class| {
                        let w = digits(pick(rng, class));
                        let r: Vec<Rq> = (0..n).map(|_| rng.rq(SplitMix64::fq)).collect();
                        (w, r)
                    };
                    let blinded = |(w, r): &(Vec<Secret<Rq>>, Vec<Rq>)| {
                        let masked: Vec<Secret<Rq>> = w.iter().zip(r).map(|(wj, rj)| *wj + *rj).collect();
                        let mask: Vec<Secret<Rq>> = r.iter().map(|rj| Secret::new(*rj)).collect();
                        by_entries(&masked).iter().zip(&by_entries(&mask)).map(|(a, b)| *a - *b).collect::<Vec<Secret<Rq>>>()
                    };
                    conclusive &= report("blinded", &label, dit, &dudect(rounds, &mut rng, build, blinded));
                }
            }
            continue;
        }
        if which == "witness" {
            let digits = |z: Vec<Secret<Fq>>| z.iter().map(|zb| Secret::<Rq>::from_coeffs(zb.lane_digits(DIGITS).0)).collect::<Vec<Secret<Rq>>>();
            let commit_secret = |w: &Vec<Secret<Rq>>| row.iter().zip(w).fold(Secret::new(Rq::ZERO), |acc, (a, wj)| acc + Secret::from(*a) * *wj);
            for (probe, reference) in WITNESS {
                let label = std::format!("{} vs {}", probe.label(), reference.label());
                let pick = move |rng: &mut SplitMix64, class| match class {
                    Class::Probe => probe.sample(rng, n),
                    Class::Random => reference.sample(rng, n),
                };
                conclusive &= report("encode", &label, dit, &dudect(encode_rounds, &mut rng, pick, encode));
                conclusive &= report("commit", &label, dit, &dudect(commit_rounds, &mut rng, |rng, class| digits(pick(rng, class)), commit_secret));
            }
            continue;
        }
        if which == "density" {
            for (percent, signs) in [(67, true), (40, true), (20, true), (10, true), (5, true), (2, true), (50, false), (2, false), (0, true)] {
                let build = |rng: &mut SplitMix64, class| match class {
                    Class::Probe => (0..n).map(|_| rng.rq(|rng| rng.sparse(percent, signs))).collect::<Vec<Rq>>(),
                    Class::Random => (0..n).map(|_| rng.rq(SplitMix64::ternary)).collect(),
                };
                let label = std::format!("{} {percent:2}%", if signs { "±1" } else { "+1" });
                conclusive &= report("commit", &label, dit, &dudect(commit_rounds, &mut rng, build, commit));
            }
            for bits in [64, 32, 16, 8, 2, 1, 0] {
                let build = |rng: &mut SplitMix64, class| match class {
                    Class::Probe => (0..n).map(|_| Secret::new(rng.fq_below_bits(bits))).collect::<Vec<Secret<Fq>>>(),
                    Class::Random => (0..n).map(|_| Secret::new(rng.fq())).collect(),
                };
                conclusive &= report("encode", &std::format!("below 2^{bits:<2}"), dit, &dudect(encode_rounds, &mut rng, build, encode));
            }
            continue;
        }
        for &k in &zeros {
            if matches!(which, "all" | "commit") {
                let build = |rng: &mut SplitMix64, class| {
                    let zero = if class == Class::Probe { rng.zero_positions(n, k) } else { std::vec![false; n] };
                    (0..n).map(|j| if zero[j] { Rq::ZERO } else { rng.rq(SplitMix64::ternary) }).collect::<Vec<Rq>>()
                };
                conclusive &= report("commit", &std::format!("zeros {k:3}/{n:<3}"), dit, &dudect(commit_rounds, &mut rng, build, commit));
            }
            if matches!(which, "all" | "encode") {
                let build = |rng: &mut SplitMix64, class| {
                    let zero = if class == Class::Probe { rng.zero_positions(n, k) } else { std::vec![false; n] };
                    (0..n).map(|b| Secret::new(if zero[b] { Fq::ZERO } else { rng.fq() })).collect::<Vec<Secret<Fq>>>()
                };
                conclusive &= report("encode", &std::format!("zeros {k:3}/{n:<3}"), dit, &dudect(encode_rounds, &mut rng, build, encode));
            }
        }
    }
    if conclusive {
        Ok(())
    } else {
        Err("inconclusive timing probe: every crop needs at least two samples per class and a finite t statistic")
    }
}

fn report(kernel: &str, probe: &str, dit: bool, o: &Outcome) -> bool {
    let max = max_t(&o.t);
    let statistic = |t: Option<f64>| t.map_or("inconclusive".into(), |t| format!("{t:+.2}"));
    println!(
        "{kernel:6} {probe:14}  DIT {}  median {:.0} ns  t {}  max|t| {}  probe − random {:+9.1} ± {:.1} ns",
        if dit { "on " } else { "off" },
        o.median_ns,
        statistic(o.t[0]),
        statistic(max),
        o.diff_ns,
        o.se_ns
    );
    for ((p, t), [probe_count, random_count]) in CROPS.iter().zip(&o.t).zip(&o.counts) {
        let crop = p.map_or("none".into(), |p| format!("{:.0}", p * 100.0));
        println!("  crop {crop:>4}: t = {}, samples probe {probe_count:.0}, random {random_count:.0}", statistic(*t));
    }
    max.is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn baseline_does_not_require_dit() {
        assert!(!set_dit(false));
    }

    #[test]
    fn dit_round_trips_when_supported() {
        if dit_supported() {
            assert!(set_dit(true));
            assert!(!set_dit(false));
        }
    }
}
