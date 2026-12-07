//! F_q, E, R_q and C against their definitions, computed here on `u128` words: each operation over
//! generated values and the edges `0`, `1`, `q − 1`. The generator has a fixed seed, so a failure
//! replays. Lean's vectors (`rq_vectors.rs`) check the same operations against Lean.

mod common;

use common::Gen;
use pgl_arith::rq::{Toom8Pieces, Toom8Products};
use pgl_arith::{B_C, Challenge, D, DRAW, E, Fq, Pieces, Products, Q, Rq};

const CASES: usize = 2000;

fn mul_mod(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % Q as u128) as u64
}

fn add_mod(a: u64, b: u64) -> u64 {
    ((a as u128 + b as u128) % Q as u128) as u64
}

fn sub_mod(a: u64, b: u64) -> u64 {
    add_mod(a, Q - b)
}

fn fq(v: u64) -> Fq {
    Fq::from_canonical(v).expect("below q")
}

/// `a · b` modulo `X^64 + 1`: the schoolbook product, `X^{i+j}` negated when `i + j ≥ 64`.
fn negacyclic(a: &Rq, b: &Rq) -> Rq {
    let mut c = [0u64; D];
    for (i, x) in a.coeffs().iter().enumerate() {
        for (j, y) in b.coeffs().iter().enumerate() {
            let p = mul_mod(x.get(), y.get());
            let k = (i + j) % D;
            c[k] = if i + j < D { add_mod(c[k], p) } else { sub_mod(c[k], p) };
        }
    }
    Rq::from_coeffs(c.map(fq))
}

#[test]
fn the_modulus_is_two_to_the_64_minus_59() {
    assert_eq!(Q as u128, (1u128 << 64) - 59);
    assert_eq!(Fq::from_canonical(Q), None);
    assert_eq!(Fq::from_canonical(Q - 1), Some(-Fq::ONE));
    assert_eq!(Fq::reduce(u64::MAX), fq(58));
}

#[test]
fn wide_field_reduction_includes_the_carry_word() {
    let modulus = u128::from(Q);
    let weight = (u128::MAX % modulus + 1) % modulus;
    for high in [0, 1, 63, u32::MAX] {
        for low in [0, modulus - 1, modulus, u128::MAX] {
            let expected = (low % modulus + u128::from(high) * weight) % modulus;
            assert_eq!(u128::from(Fq::from_u160(low, high).get()), expected);
        }
    }
}

#[test]
fn field_operations_are_arithmetic_mod_q() {
    let mut g = Gen(21);
    for _ in 0..100 * CASES {
        let (a, b) = (g.fq(), g.fq());
        let (x, y) = (a.get(), b.get());
        assert_eq!((a + b).get(), add_mod(x, y));
        assert_eq!((a - b).get(), sub_mod(x, y));
        assert_eq!((a * b).get(), mul_mod(x, y));
        assert_eq!((-a).get(), sub_mod(0, x));
        let w = g.next();
        assert_eq!(Fq::reduce(w).get(), w % Q);
        let z = w as i64;
        assert_eq!(Fq::from_i64(z).get(), (z as i128).rem_euclid(Q as i128) as u64);
        let c = a.centre() as i128;
        assert!(-(Q as i128) / 2 < c && c <= Q as i128 / 2);
        assert_eq!(c.rem_euclid(Q as i128) as u64, x);
        assert_eq!(a.abs_centre() as i128, c.abs());
    }
    assert_eq!(fq(3).inv() * fq(3), Fq::ONE);
    assert_eq!(fq(Q - 2).pow(Q - 1), Fq::ONE);
}

#[test]
fn e_is_f_q_adjoin_the_square_root_of_two() {
    let largest = E { re: fq(Q - 1), im: fq(Q - 1) };
    assert_eq!(largest * largest, E { re: fq(3), im: fq(2) });
    let u = E { re: Fq::ZERO, im: Fq::ONE };
    assert_eq!(u * u, E::from_base(fq(2)));
    assert_eq!((u + u) * u.scale(fq(4).inv()), E::ONE, "(2u)⁻¹ = u/4");
    let mut g = Gen(22);
    for _ in 0..CASES {
        let (a, b) = (E { re: g.fq(), im: g.fq() }, E { re: g.fq(), im: g.fq() });
        let (ar, ai, br, bi) = (a.re.get(), a.im.get(), b.re.get(), b.im.get());
        let re = add_mod(mul_mod(ar, br), mul_mod(2, mul_mod(ai, bi)));
        let im = add_mod(mul_mod(ar, bi), mul_mod(ai, br));
        assert_eq!(a * b, E { re: fq(re), im: fq(im) });
    }
}

#[test]
fn x_to_the_64_is_minus_one() {
    let monomial = |k: usize| Rq::from_coeffs(core::array::from_fn(|i| if i == k { Fq::ONE } else { Fq::ZERO }));
    assert_eq!(monomial(1) * monomial(D - 1), -Rq::ONE);
    assert_eq!(monomial(D / 2) * monomial(D / 2), -Rq::ONE);
}

#[test]
fn a_product_is_the_negacyclic_convolution() {
    let mut g = Gen(23);
    for _ in 0..CASES {
        let (a, b) = (g.rq(), g.rq());
        assert_eq!(a * b, negacyclic(&a, &b));
    }
    let top = Rq::from_coeffs([fq(Q - 1); D]);
    assert_eq!(top * top, negacyclic(&top, &top));
}

/// `mul_acc` adds onto what is there, as every Ajtai row sums its products.
#[test]
fn products_accumulate() {
    let mut g = Gen(24);
    for _ in 0..CASES / 10 {
        let mut acc = g.rq();
        let mut want = acc;
        for _ in 0..=g.below(64) {
            let (a, b) = (g.rq(), g.rq());
            acc.mul_acc(&a, &b);
            want += negacyclic(&a, &b);
        }
        assert_eq!(acc, want);
    }
}

/// `Products`: a sum of ring products kept unreduced, as the commitment keeps each of its sums over
/// a piece of columns, is the sum of the products. The edges are zero, `q − 1` everywhere, and
/// `q − 1` in the low half with zero in the high half, whose halves are `q − 1` everywhere, so
/// nearly every 128-bit addition wraps. The last sum is the most a sum takes at v1: the `2^20`
/// columns of a commitment on one thread, each of those pairs.
#[test]
fn unreduced_sums_of_products_are_the_sums() {
    let top = fq(Q - 1);
    let low_top = Rq::from_coeffs(core::array::from_fn(|i| if i < D / 2 { top } else { Fq::ZERO }));
    let edges = [Rq::ZERO, Rq::from_coeffs([top; D]), low_top];
    let mut g = Gen(29);
    let mut pairs: Vec<(Rq, Rq)> = (0..64).map(|_| (g.rq(), g.rq())).collect();
    for a in edges {
        for b in edges {
            pairs.push((a, b));
        }
    }
    let pieces = |a: &Rq| {
        let mut out = Pieces::ZERO;
        a.pieces(&mut out);
        out
    };
    let samples = |a: &Rq| {
        let mut out = Toom8Pieces::ZERO;
        out.prepare(a);
        out
    };
    let mut toom = Toom8Products::default();
    let (mut sum, mut want) = (Products::ZERO, Rq::ZERO);
    for (a, b) in &pairs {
        sum.add(&pieces(a), &pieces(b));
        toom.add(&samples(a), &samples(b));
        want += negacyclic(a, b);
    }
    assert_eq!(sum.value(), want);
    assert_eq!(toom.value(), want);
    for (a, b) in &pairs {
        let mut one = Toom8Products::default();
        one.add(&samples(a), &samples(b));
        assert_eq!(one.value(), negacyclic(a, b));
        let mut one = Products::ZERO;
        one.add(&pieces(a), &pieces(b));
        assert_eq!(one.value(), negacyclic(a, b));
    }
    let n = 1u64 << 20;
    let x = pieces(&low_top);
    let y = samples(&low_top);
    let mut toom = Toom8Products::default();
    let mut sum = Products::ZERO;
    for _ in 0..n {
        sum.add(&x, &x);
        toom.add(&y, &y);
    }
    let want = negacyclic(&low_top, &low_top).scale(fq(n));
    assert_eq!(sum.value(), want);
    assert_eq!(toom.value(), want);
}

#[test]
fn prepared_products_of_the_64_basis_monomials_are_negacyclic() {
    use pgl_arith::rq::evaluations::{EvaluationProducts, Evaluations};

    let basis: [Rq; D] = core::array::from_fn(|i| {
        let mut monomial = Rq::ZERO;
        monomial.coeffs_mut()[i] = Fq::ONE;
        monomial
    });
    let evaluations = basis.map(|x| {
        let mut points = Evaluations::ZERO;
        x.evaluations(&mut points);
        points
    });
    for (i, left) in evaluations.iter().enumerate() {
        for (j, right) in evaluations.iter().enumerate() {
            let mut product = EvaluationProducts::ZERO;
            product.add(left, right);
            let expected = if i + j < D { basis[i + j] } else { -basis[i + j - D] };
            assert_eq!(product.value(), expected);
        }
    }
}

#[test]
fn prepared_evaluations_give_the_sum_of_negacyclic_products() {
    use pgl_arith::rq::evaluations::{EvaluationProducts, Evaluations};

    let mut g = Gen(71);
    let edge = Rq::from_coeffs([fq(Q - 1); D]);
    // Both CRT halves now contain 32 maximum canonical coefficients. Every bounded
    // dot product in the prepared transform reaches its largest possible input.
    let max_half = Rq::from_coeffs(core::array::from_fn(|i| if i < D / 2 { fq(Q - 1) } else { Fq::ZERO }));
    let (mut left, mut right) = (Evaluations::ZERO, Evaluations::ZERO);
    let mut sums = EvaluationProducts::ZERO;
    let mut expected = Rq::ZERO;
    for (x, y) in [(Rq::ZERO, edge), (edge, edge), (Rq::ONE, edge), (max_half, max_half)]
        .into_iter().chain((0..CASES).map(|_| (g.rq(), g.rq()))) {
        x.evaluations(&mut left);
        y.evaluations(&mut right);
        sums.add(&left, &right);
        expected += negacyclic(&x, &y);
    }
    assert_eq!(sums.value(), expected);

    let mut minus_one = Evaluations::ZERO;
    Rq::constant(-Fq::ONE).evaluations(&mut minus_one);
    let mut tiled = EvaluationProducts::ZERO;
    for _ in 0..2 {
        tiled.add_columns([&minus_one; 8], [&minus_one; 8]);
    }
    assert_eq!(tiled.value(), Rq::constant(fq(16)));

    // Each partial sum wraps repeatedly and merging the low words adds one more carry.
    let mut partial = EvaluationProducts::ZERO;
    partial.add_columns([&minus_one; 8], [&minus_one; 8]);
    let mut merged = partial;
    merged.merge(&partial);
    assert_eq!(merged.value(), tiled.value());

    // Start at sixteen columns and repeatedly join two equal disjoint sums.
    for _ in 4..49 {
        let other = merged;
        merged.merge(&other);
    }
    assert_eq!(merged.value(), Rq::constant(Fq::reduce(1 << 49)));

    let (mut masked, mut mask) = (EvaluationProducts::ZERO, EvaluationProducts::ZERO);
    let (mut expected_masked, mut expected_mask) = (EvaluationProducts::ZERO, EvaluationProducts::ZERO);
    for _ in 0..2 {
        let mut evaluations = || {
            let mut out = Evaluations::ZERO;
            g.rq().evaluations(&mut out);
            out
        };
        let key = [(); 8].map(|_| evaluations());
        let ws = [(); 8].map(|_| evaluations());
        let rs = [(); 8].map(|_| evaluations());
        masked.add_pair(&mut mask, key.each_ref(), ws.each_ref(), rs.each_ref());
        expected_masked.add_columns(key.each_ref(), ws.each_ref());
        expected_mask.add_columns(key.each_ref(), rs.each_ref());
    }
    assert_eq!(masked.value(), expected_masked.value());
    assert_eq!(mask.value(), expected_mask.value());
}

#[test]
fn the_ring_is_commutative_associative_and_distributive() {
    let mut g = Gen(25);
    for _ in 0..CASES / 4 {
        let (a, b, c, k) = (g.rq(), g.rq(), g.rq(), g.fq());
        assert_eq!(a * b, b * a);
        assert_eq!((a * b) * c, a * (b * c));
        assert_eq!(a * (b + c), a * b + a * c);
        assert_eq!(a * Rq::ONE, a);
        assert_eq!(a * Rq::constant(k), a.scale(k));
    }
}

/// Coefficient `h` is digit `h` of `x_0 + q x_1 + q^2 x_2 + …` in base 5, minus 2. With
/// `x_2 = x_3 = x_4 = 0` the number fits a `u128`, so its digits are computed here directly; every
/// challenge lies in `C = [−2, 2]^64`.
#[test]
fn a_challenge_is_the_base_5_digits_of_its_draw() {
    assert_eq!(B_C, 2);
    let base = u128::from(2 * B_C + 1);
    let mut g = Gen(26);
    for _ in 0..CASES {
        let (x0, x1) = (g.fq(), g.fq());
        let mut draw = [Fq::ZERO; DRAW];
        draw[..2].copy_from_slice(&[x0, x1]);
        let mut n = u128::from(x0.get()) + u128::from(Q) * u128::from(x1.get());
        let want: [i64; D] = core::array::from_fn(|_| {
            let digit = n % base;
            n /= base;
            digit as i64 - 2
        });
        assert_eq!(Challenge::from_draw(&draw).ring().centred(), want);
        let c = Challenge::from_draw(&core::array::from_fn(|_| g.fq()));
        assert!(c.ring().is_challenge());
        assert!(c.ring().inf_norm() <= B_C);
    }
    let three = Rq::constant(fq(3));
    assert!(!three.is_challenge() && !(-three).is_challenge());
}

#[test]
fn toom_basis_products_are_negacyclic() {
    let basis: [Rq; D] = core::array::from_fn(|i| Rq::from_coeffs(core::array::from_fn(|j| if i == j { Fq::ONE } else { Fq::ZERO })));
    let samples = basis.map(|r| {
        let mut sample = Toom8Pieces::ZERO;
        sample.prepare(&r);
        sample
    });
    for i in 0..D {
        for j in 0..D {
            let mut sum = Toom8Products::default();
            sum.add(&samples[i], &samples[j]);
            let want = if i + j < D { basis[i + j] } else { -basis[i + j - D] };
            assert_eq!(sum.value(), want, "X^{i} · X^{j}");
        }
    }
}
