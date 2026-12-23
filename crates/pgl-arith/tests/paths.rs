//! Forced-path conformance: every accumulation schedule of `Toom8Products`, every fast-path helper
//! of `E`, and the wide reductions of `Fq` against `vectors/rq/toom8x4.json`, `vectors/rq/ring.json`
//! and textbook modular arithmetic.

use std::collections::BTreeSet;

use pgl_arith::rq::{Toom8Pieces, Toom8Products};
use pgl_arith::{D, E, Fq, Q, Rq};
use pgl_testvec::{Case, load};

const HALF: u64 = (Q - 1) / 2;
const QW: u128 = Q as u128;

fn fq(v: u64) -> Fq {
    Fq::from_canonical(v).expect("canonical")
}

fn ring(w: [u64; D]) -> Rq {
    Rq::from_coeffs(w.map(fq))
}

fn rings(case: &Case, key: &str) -> Vec<Rq> {
    case.rings(key).into_iter().map(ring).collect()
}

fn mulq(a: u64, b: u64) -> u64 {
    (u128::from(a) * u128::from(b) % QW) as u64
}

fn addq(a: u64, b: u64) -> u64 {
    ((u128::from(a) + u128::from(b)) % QW) as u64
}

fn subq(a: u64, b: u64) -> u64 {
    ((u128::from(a) + QW - u128::from(b) % QW) % QW) as u64
}

fn schoolbook(a: &Rq, b: &Rq) -> Rq {
    let mut acc = [0u64; D];
    for (i, x) in a.coeffs().iter().enumerate() {
        for (j, y) in b.coeffs().iter().enumerate() {
            let p = mulq(x.get(), y.get());
            let k = (i + j) % D;
            acc[k] = if i + j < D { addq(acc[k], p) } else { subq(acc[k], p) };
        }
    }
    ring(acc)
}

fn prefix_dots(a: &[Rq], b: &[Rq]) -> Vec<Rq> {
    let mut dots = vec![Rq::ZERO];
    let mut sum = Rq::ZERO;
    for (x, y) in a.iter().zip(b) {
        sum += schoolbook(x, y);
        dots.push(sum);
    }
    dots
}

fn prepare(xs: &[Rq]) -> Vec<Toom8Pieces> {
    xs.iter()
        .map(|x| {
            let mut p = Toom8Pieces::ZERO;
            p.prepare(x);
            p
        })
        .collect()
}

fn flat<'a>(pairs: impl Iterator<Item = (&'a Toom8Pieces, &'a Toom8Pieces)>) -> Toom8Products {
    let mut acc = Toom8Products::ZERO;
    for (x, y) in pairs {
        acc.add(x, y);
    }
    acc
}

fn merged(mut left: Toom8Products, right: &Toom8Products) -> Toom8Products {
    left.merge(right);
    left
}

/// Full `chunk`-column blocks, then the remainder as blocks of 4, 2 and 1 columns. At `chunk = 4`
/// this is `add_uncached_toom8`'s schedule in `protogalattice::support::backend::cpu`.
fn schedule(columns: usize, chunk: usize) -> Vec<usize> {
    let mut blocks = vec![chunk; columns / chunk];
    let mut rest = columns % chunk;
    for size in [4, 2, 1] {
        while rest >= size {
            blocks.push(size);
            rest -= size;
        }
    }
    blocks
}

fn add_contiguous_block(acc: &mut Toom8Products, key: &[Toom8Pieces], words: &[Toom8Pieces]) {
    macro_rules! dispatch {
        ($($n:literal),+) => {
            match key.len() {
                $($n => acc.add_contiguous::<$n>(
                    key.try_into().expect("key block"),
                    words.try_into().expect("word block"),
                ),)+
                n => panic!("no add_contiguous::<{n}> block"),
            }
        };
    }
    dispatch!(1, 2, 3, 4, 5, 6, 7, 8);
}

fn add_pair_contiguous_block(
    acc: &mut Toom8Products,
    mask_acc: &mut Toom8Products,
    key: &[Toom8Pieces],
    masked: &[Toom8Pieces],
    mask: &[Toom8Pieces],
) {
    macro_rules! dispatch {
        ($($n:literal),+) => {
            match key.len() {
                $($n => acc.add_pair_contiguous::<$n>(
                    mask_acc,
                    key.try_into().expect("key block"),
                    masked.try_into().expect("masked block"),
                    mask.try_into().expect("mask block"),
                ),)+
                n => panic!("no add_pair_contiguous::<{n}> block"),
            }
        };
    }
    dispatch!(1, 2, 4, 8);
}

fn contiguous(key: &[Toom8Pieces], words: &[Toom8Pieces], blocks: &[usize]) -> Toom8Products {
    let mut acc = Toom8Products::ZERO;
    let mut at = 0;
    for &size in blocks {
        add_contiguous_block(&mut acc, &key[at..at + size], &words[at..at + size]);
        at += size;
    }
    assert_eq!(at, key.len(), "schedule {blocks:?} covers every column");
    acc
}

fn pair_contiguous(
    key: &[Toom8Pieces],
    masked: &[Toom8Pieces],
    mask: &[Toom8Pieces],
    blocks: &[usize],
) -> (Toom8Products, Toom8Products) {
    let (mut acc, mut mask_acc) = (Toom8Products::ZERO, Toom8Products::ZERO);
    let mut at = 0;
    for &size in blocks {
        let r = at..at + size;
        add_pair_contiguous_block(&mut acc, &mut mask_acc, &key[r.clone()], &masked[r.clone()], &mask[r]);
        at += size;
    }
    assert_eq!(at, key.len(), "schedule {blocks:?} covers every column");
    (acc, mask_acc)
}

struct ToomCase {
    label: String,
    a: Vec<Rq>,
    b: Vec<Rq>,
    pa: Vec<Toom8Pieces>,
    pb: Vec<Toom8Pieces>,
    prefix: Vec<Rq>,
    dot: Rq,
    fixture_mask: Option<(Vec<Rq>, Rq)>,
}

impl ToomCase {
    fn len(&self) -> usize {
        self.a.len()
    }

    /// The Lean `dot` for the whole case, the schoolbook dot for a proper prefix.
    fn expected(&self, len: usize) -> Rq {
        if len == self.len() { self.dot } else { self.prefix[len] }
    }
}

fn toom_cases() -> Vec<ToomCase> {
    let file = load("rq/toom8x4.json");
    assert_eq!(file.cases.len(), 22);
    file.cases
        .iter()
        .map(|case| {
            let label = case.str("label").to_owned();
            let (a, b) = (rings(case, "a"), rings(case, "b"));
            assert_eq!(a.len(), b.len(), "{label}");
            assert!(!a.is_empty(), "{label}");
            let dot = ring(case.ring("dot"));
            let prefix = prefix_dots(&a, &b);
            assert_eq!(prefix[a.len()], dot, "{label}: schoolbook dot");
            let sched = case.sub("schedule");
            let fixture_mask =
                (sched.str("kind") == "pair_contiguous").then(|| (rings(&sched, "mask"), ring(sched.ring("mask_dot"))));
            ToomCase { pa: prepare(&a), pb: prepare(&b), label, a, b, prefix, dot, fixture_mask }
        })
        .collect()
}

#[test]
fn toom8x4_flat_order_invariance() {
    for c in &toom_cases() {
        let forward = flat(c.pa.iter().zip(&c.pb));
        let reversed = flat(c.pa.iter().zip(&c.pb).rev());
        assert_eq!(forward.value(), c.dot, "{}: forward", c.label);
        assert_eq!(reversed.value(), c.dot, "{}: reversed", c.label);
    }
}

#[test]
fn toom8x4_contiguous_chunks_and_uncached_remainders() {
    let mut uncached = BTreeSet::new();
    for c in &toom_cases() {
        for len in 0..=c.len() {
            for chunk in 1..=8 {
                let blocks = schedule(len, chunk);
                let got = contiguous(&c.pa[..len], &c.pb[..len], &blocks).value();
                assert_eq!(got, c.expected(len), "{}: len={len} blocks={blocks:?}", c.label);
                if chunk == 4 {
                    uncached.insert(blocks);
                }
            }
        }
    }
    for covered in [vec![2usize, 1], vec![4, 2, 1], vec![4, 4, 2, 1], vec![4, 4, 4, 2, 1]] {
        assert!(uncached.contains(&covered), "no fixture exercises the uncached schedule {covered:?}");
    }
}

#[test]
fn toom8x4_pair_contiguous_chunks_with_distinct_and_self_masks() {
    for c in &toom_cases() {
        let n = c.len();
        let derived: Vec<Rq> = (0..n).map(|i| c.a[i] + c.b[(i + 1) % n]).collect();
        let mut masks = vec![("derived", prepare(&derived), prefix_dots(&c.a, &derived))];
        if let Some((mask, mask_dot)) = &c.fixture_mask {
            let prefix = prefix_dots(&c.a, mask);
            assert_eq!(prefix[n], *mask_dot, "{}: schoolbook mask_dot", c.label);
            masks.push(("fixture", prepare(mask), prefix));
        }
        for len in 0..=n {
            for chunk in [1, 2, 4, 8] {
                let blocks = schedule(len, chunk);
                let (key, words) = (&c.pa[..len], &c.pb[..len]);
                for (name, pm, mask_prefix) in &masks {
                    let (acc, mask_acc) = pair_contiguous(key, words, &pm[..len], &blocks);
                    assert_eq!(acc.value(), c.expected(len), "{}: {name} masked len={len} {blocks:?}", c.label);
                    assert_eq!(mask_acc.value(), mask_prefix[len], "{}: {name} mask len={len} {blocks:?}", c.label);
                }
                let (acc, mask_acc) = pair_contiguous(key, words, words, &blocks);
                assert_eq!(acc.value(), c.expected(len), "{}: self masked len={len} {blocks:?}", c.label);
                assert_eq!(mask_acc.value(), c.expected(len), "{}: self mask len={len} {blocks:?}", c.label);
            }
        }
    }
}

#[test]
fn toom8x4_merge_split_points_and_associativity() {
    for c in &toom_cases() {
        let n = c.len();
        let segment = |lo: usize, hi: usize| flat(c.pa[lo..hi].iter().zip(&c.pb[lo..hi]));
        for k in 0..=n {
            let (left, right) = (segment(0, k), segment(k, n));
            assert_eq!(merged(left, &right).value(), c.dot, "{}: left+right at {k}", c.label);
            assert_eq!(merged(right, &left).value(), c.dot, "{}: right+left at {k}", c.label);

            let contiguous_left = contiguous(&c.pa[..k], &c.pb[..k], &schedule(k, 4));
            let (pair_right, _) = pair_contiguous(&c.pa[k..], &c.pb[k..], &c.pb[k..], &schedule(n - k, 8));
            assert_eq!(merged(contiguous_left, &pair_right).value(), c.dot, "{}: mixed paths at {k}", c.label);

            for j in k..=n {
                let (x, y, z) = (segment(0, k), segment(k, j), segment(j, n));
                let left_first = merged(merged(x, &y), &z);
                let right_first = merged(x, &merged(y, &z));
                assert_eq!(left_first.value(), c.dot, "{}: (A+B)+C at {k},{j}", c.label);
                assert_eq!(right_first.value(), c.dot, "{}: A+(B+C) at {k},{j}", c.label);
            }
        }
    }
}

#[test]
fn ring_json_single_product_paths() {
    assert_eq!(Toom8Products::ZERO.value(), Rq::ZERO);
    for case in &load("rq/ring.json").cases {
        let label = case.str("label");
        let (a, b) = (ring(case.ring("a")), ring(case.ring("b")));
        let expected = ring(case.ring("mul"));
        assert_eq!(schoolbook(&a, &b), expected, "{label}: schoolbook");
        assert_eq!(a * b, expected, "{label}: Rq::mul");
        let square = schoolbook(&a, &a);
        let prepared = prepare(&[a, b]);
        let (pa, pb) = (prepared[0], prepared[1]);

        let mut single = Toom8Products::ZERO;
        single.add(&pa, &pb);
        assert_eq!(single.value(), expected, "{label}: add");

        let mut swapped = Toom8Products::ZERO;
        swapped.add(&pb, &pa);
        assert_eq!(swapped.value(), expected, "{label}: add swapped");

        let mut chunked = Toom8Products::ZERO;
        chunked.add_contiguous::<1>(&[pa], &[pb]);
        assert_eq!(chunked.value(), expected, "{label}: add_contiguous::<1>");

        let (mut masked, mut mask) = (Toom8Products::ZERO, Toom8Products::ZERO);
        masked.add_pair_contiguous::<1>(&mut mask, &[pa], &[pb], &[pa]);
        assert_eq!(masked.value(), expected, "{label}: add_pair_contiguous::<1> masked");
        assert_eq!(mask.value(), square, "{label}: add_pair_contiguous::<1> mask a*a");

        let (mut masked, mut mask) = (Toom8Products::ZERO, Toom8Products::ZERO);
        masked.add_pair_contiguous::<1>(&mut mask, &[pa], &[pb], &[pb]);
        assert_eq!(masked.value(), expected, "{label}: add_pair_contiguous::<1> self masked");
        assert_eq!(mask.value(), expected, "{label}: add_pair_contiguous::<1> self mask");

        assert_eq!(merged(Toom8Products::ZERO, &single).value(), expected, "{label}: ZERO.merge(single)");
        assert_eq!(merged(single, &Toom8Products::ZERO).value(), expected, "{label}: single.merge(ZERO)");
    }
}

fn e(re: u64, im: u64) -> E {
    E { re: fq(re), im: fq(im) }
}

fn textbook_add(x: E, y: E) -> E {
    e(addq(x.re.get(), y.re.get()), addq(x.im.get(), y.im.get()))
}

fn textbook_sub(x: E, y: E) -> E {
    e(subq(x.re.get(), y.re.get()), subq(x.im.get(), y.im.get()))
}

fn textbook_mul(x: E, y: E) -> E {
    let (a, b, c, d) = (x.re.get(), x.im.get(), y.re.get(), y.im.get());
    e(addq(mulq(a, c), mulq(2, mulq(b, d))), addq(mulq(a, d), mulq(b, c)))
}

fn textbook_lerp(x: E, y: E, r: E) -> E {
    textbook_add(x, textbook_mul(textbook_sub(y, x), r))
}

const EDGES: [u64; 6] = [0, 1, HALF, HALF + 1, Q - 2, Q - 1];

/// Every pair of edge limbs, then two elements per `rq/ring.json` case built from its
/// coefficients, so both limbs range over the fixture's values.
fn e_pool() -> Vec<E> {
    let mut pool: Vec<E> = EDGES.iter().flat_map(|&re| EDGES.iter().map(move |&im| e(re, im))).collect();
    for (i, case) in load("rq/ring.json").cases.iter().enumerate() {
        let (a, b, mul) = (case.ring("a"), case.ring("b"), case.ring("mul"));
        let k = i % D;
        pool.push(e(a[k], b[k]));
        pool.push(e(mul[(k + 17) % D], a[D - 1 - k]));
    }
    let generic = pool.iter().filter(|x| x.re.get() > 1 && x.im.get() > 1).count();
    assert!(generic >= 200, "only {generic} elements with both limbs above 1");
    pool
}

#[test]
fn e_fast_paths_match_textbook() {
    let pool = e_pool();
    let len = pool.len();
    for (i, &x) in pool.iter().enumerate() {
        assert_eq!(x.square(), textbook_mul(x, x), "square {x:?}");
        for (j, &y) in pool.iter().enumerate() {
            let product = textbook_mul(x, y);
            assert_eq!(x * y, product, "mul {x:?} {y:?}");
            assert_eq!(x.mul_pre(y, y.im + y.im), product, "mul_pre {x:?} {y:?}");

            for (other, r) in [(y, pool[(i * 31 + j * 17 + 5) % len]), (pool[(i * 13 + j * 7 + 3) % len], y)] {
                let lerp = textbook_lerp(x, other, r);
                assert_eq!(x.fused_lerp(other, r), lerp, "fused_lerp {x:?} {other:?} {r:?}");
                assert_eq!(x.fused_lerp_pre(other, r, r.im + r.im), lerp, "fused_lerp_pre {x:?} {other:?} {r:?}");
                for (low, high) in [(x.re, other.re), (x.im, other.im)] {
                    let base = textbook_lerp(E::from_base(low), E::from_base(high), r);
                    assert_eq!(E::fused_lerp_base(low, high, r), base, "fused_lerp_base {low:?} {high:?} {r:?}");
                }
            }
        }
    }
}

fn textbook_weighted(weights: &[E], word: impl Fn(usize) -> u64) -> E {
    weights.iter().enumerate().fold(E::ZERO, |sum, (i, w)| {
        let x = word(i) % Q;
        textbook_add(sum, e(mulq(x, w.re.get()), mulq(x, w.im.get())))
    })
}

fn check_weighted_words<const N: usize>(pool: &[E], words: &[u64]) {
    for start in 0..pool.len() {
        let weights: [E; N] = core::array::from_fn(|i| pool[(start + 7 * i) % pool.len()]);
        let word = |i: usize| words[(3 * start + i) % words.len()];
        assert_eq!(E::weighted_words(&weights, word), textbook_weighted(&weights, word), "N={N} start={start}");
    }
    let maximal = [e(Q - 1, Q - 1); N];
    assert_eq!(
        E::weighted_words(&maximal, |_| u64::MAX),
        textbook_weighted(&maximal, |_| u64::MAX),
        "N={N} maximal"
    );
}

#[test]
fn e_weighted_words_match_textbook() {
    let pool = e_pool();
    let mut words = vec![0, 1, HALF, Q - 1, Q, Q + 1, u64::MAX - 1, u64::MAX];
    words.extend(pool.iter().flat_map(|x| [x.re.get(), x.im.get()]));
    check_weighted_words::<1>(&pool, &words);
    check_weighted_words::<2>(&pool, &words);
    check_weighted_words::<4>(&pool, &words);
    check_weighted_words::<8>(&pool, &words);
    check_weighted_words::<16>(&pool, &words);
}

#[test]
fn fq_from_u160_at_wide_boundaries() {
    let two_64 = (u128::from(u64::MAX) + 1) % QW;
    let two_128 = two_64 * two_64 % QW;
    let textbook = |low: u128, high: u32| ((low % QW + u128::from(high) * two_128 % QW) % QW) as u64;

    let square = u128::from(Q - 1) * u128::from(Q - 1);
    let lows = [
        0,
        1,
        QW - 1,
        QW,
        QW + 1,
        u128::from(u64::MAX),
        u128::from(u64::MAX) + 1,
        square,
        square.wrapping_add(square),
        1 << 127,
        u128::MAX - 59,
        u128::MAX - 1,
        u128::MAX,
    ];
    for low in lows {
        for high in [0, 1, 2, 59, 3481, u32::MAX - 1, u32::MAX] {
            assert_eq!(Fq::from_u160(low, high).get(), textbook(low, high), "low={low} high={high}");
        }
    }

    let deficit = square.wrapping_neg();
    let sum_of_squares = |k: u64| ((u128::from(k) * deficit).wrapping_neg(), (k - 1) as u32);
    let (mut low, mut high) = (0u128, 0u32);
    for k in 1..=64 {
        let (next, carry) = low.overflowing_add(square);
        low = next;
        high += u32::from(carry);
        assert_eq!((low, high), sum_of_squares(k), "{k} squares accumulated");
    }
    for k in [1, 2, 3, 59, 64, 1 << 16, 1 << 31, u64::from(u32::MAX), 1 << 32] {
        let (low, high) = sum_of_squares(k);
        assert_eq!(Fq::from_u160(low, high).get(), k % Q, "{k} * (q - 1)^2");
        assert_eq!(Fq::from_u160(low, high).get(), textbook(low, high), "{k} * (q - 1)^2 textbook");
    }
}

#[test]
fn fq_reduce_signed_and_centre_boundaries() {
    for v in [0, 1, 58, 59, HALF, HALF + 1, Q - 2, Q - 1, Q, Q + 1, Q + 58, u64::MAX - 1, u64::MAX] {
        assert_eq!(Fq::reduce(v).get(), v % Q, "reduce {v}");
    }

    let signed = [i64::MIN, i64::MIN + 1, -(HALF as i64), -59, -2, -1, 0, 1, 2, 59, HALF as i64, i64::MAX - 1, i64::MAX];
    for z in signed {
        assert_eq!(i128::from(Fq::from_i64(z).get()), i128::from(z).rem_euclid(i128::from(Q)), "from_i64 {z}");
    }

    let q = i128::from(Q);
    let canonical = [0, 1, 2, HALF - 1, HALF, HALF + 1, HALF + 2, Q - 2, Q - 1];
    for x in canonical.map(fq).into_iter().chain(signed.map(Fq::from_i64)) {
        let c = i128::from(x.centre());
        assert!((1 - q..=q).contains(&(2 * c)), "centre {x:?} = {c} out of (-q/2, q/2]");
        assert_eq!((c - i128::from(x.get())).rem_euclid(q), 0, "centre {x:?} = {c} not congruent");
        assert_eq!(Fq::from_i64(x.centre()), x, "centre {x:?} round trip");
        assert_eq!(x.abs_centre(), x.centre().unsigned_abs(), "abs_centre {x:?}");
    }
    for z in [-(HALF as i64), -1, 0, 1, HALF as i64] {
        assert_eq!(Fq::from_i64(z).centre(), z, "centre of a centred {z}");
    }
}

#[test]
fn fq_operators_at_boundaries() {
    let edges = [0, 1, 2, 58, 59, HALF, HALF + 1, Q - 2, Q - 1];
    for a in edges {
        assert_eq!((-fq(a)).get(), subq(0, a), "-{a}");
        for b in edges {
            assert_eq!((fq(a) + fq(b)).get(), addq(a, b), "{a} + {b}");
            assert_eq!((fq(a) - fq(b)).get(), subq(a, b), "{a} - {b}");
            assert_eq!((fq(a) * fq(b)).get(), mulq(a, b), "{a} * {b}");
        }
    }
}
