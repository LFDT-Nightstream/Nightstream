//! The digits' kernels at their edges. A column of v1's layout holds DR-010's balanced ternary
//! digits of its value on its 41 lanes (`encodeLaneC`). Balanced ternary is unique for
//! `|c| ≤ (3^41 − 1)/2`, which holds every centred value, so digits in `{−1, 0, 1}` that recompose
//! it are Lean's `balDigits 3 1 41`, whatever computed them. `tests::lane` checks the encoder
//! against the vectors' witnesses. The merged sum-check's coefficient rounds and the next
//! witness's product read these digits as small integers.

use std::vec::Vec;

use pgl_arith::{Challenge, D, DRAW, E, Fq, Q, Rq};

use crate::backend::{ChallengeRows, Reason, Secret, SecretVec};
use crate::folding::{Layout, Owners};
use crate::backend::claims::encode;
use crate::folding::claims::range::range_poly;

/// Each value's digits on v1's 41 lanes, a ring element each, and whether it fits them.
fn v1_digits(z: &[Fq]) -> (Vec<Rq>, Vec<Fq>) {
    z.iter().map(|&v| {
        let (digits, outside) = Secret::new(v).lane_digits(41);
        (Secret::<Rq>::from_coeffs(digits).declassify(Reason::Export), outside.declassify(Reason::Export))
    }).unzip()
}

/// 0, ±1, ±(q − 1)/2 and its neighbours, every `(3^k ∓ 1)/2` (the largest value with `k` digits and
/// the smallest whose digits carry into a `k+1`-th), every `3^k` that is a centred value, and a
/// spread of other words.
fn centred_values() -> Vec<i64> {
    let half = ((Q - 1) / 2) as i64;
    let pow3 = |k: u32| 3i128.pow(k);
    let mut c = std::vec![0, 1, half - 1, half];
    for k in 1..=40 {
        c.extend([(pow3(k) - 1) / 2, (pow3(k) + 1) / 2].map(|v| v as i64));
        if pow3(k) <= half as i128 {
            c.push(pow3(k) as i64);
        }
    }
    let negated: Vec<i64> = c.iter().map(|v| -v).collect();
    c.extend(negated);
    c.extend((0..1000u64).map(|i| Fq::reduce(i.wrapping_mul(0x9E37_79B9_7F4A_7C15)).centre()));
    c
}

fn digits_by_division(value: i64, width: usize) -> ([Fq; D], Fq) {
    let mut rest = value;
    let mut digits = [Fq::ZERO; D];
    for digit in digits.iter_mut().take(width) {
        let d = (rest + 1).rem_euclid(3) - 1;
        rest = (rest - d) / 3;
        *digit = Fq::from_i64(d);
    }
    (digits, Fq::reduce(u64::from(rest != 0)))
}

#[test]
fn scaled_ring_products_keep_all_low_word_carries() {
    let mut sum = Secret::new(crate::backend::Scaled::default());
    let x = Rq::from_coeffs(core::array::from_fn(|i| [Fq::ZERO, Fq::ONE, -Fq::ONE, -Fq::reduce(2)][i % 4]));
    let mut weight = Fq::ZERO;
    for i in 0..4097 {
        let k = [-Fq::ONE, -Fq::reduce(2), Fq::ONE][i % 3];
        sum.add(k, &Secret::new(x));
        weight += k;
    }
    assert_eq!(sum.value().declassify(Reason::Export), x.scale(weight));
}

#[test]
fn fresh_digit_claims_match_ring_scaling_across_word_boundaries() {
    use crate::backend::{ClaimScale, TernaryScaled};
    let mut sum = Secret::new(TernaryScaled::default());
    let mut expected = Rq::ZERO;
    for i in 0..257 {
        let x = Rq::from_coeffs(core::array::from_fn(|t| [-Fq::ONE, Fq::ZERO, Fq::ONE][(i + t) % 3]));
        let scalar = [0, 1, u64::from(u32::MAX), 1 << 32, 1 << 63, Q - 1][i % 6];
        let c = Fq::reduce(scalar);
        TernaryScaled::accumulate(&mut sum, c, &TernaryScaled::prepare(&Secret::new(x)));
        expected += x.scale(c);
    }
    assert_eq!(TernaryScaled::finish(&sum).declassify(Reason::Export), expected);
}

#[test]
fn ternary_chunking_and_span_counts_match_division() {
    let half = ((Q - 1) / 2) as i64;
    let mut values = centred_values();
    for width in 1..=40 {
        let below = ((3i128.pow(width) - 1) / 2 - 1) as i64;
        values.extend([below, -below]);
    }
    values.extend([half - 2, 2 - half]);
    for width in (0..=D).chain([D + 1, 2 * D, usize::MAX]) {
        for &c in &values {
            let value = Secret::new(Fq::from_i64(c));
            let (digits, outside) = value.lane_digits(width);
            let (expected_digits, expected_outside) = digits_by_division(c, width);
            assert_eq!(digits.map(|d| d.declassify(Reason::Export)), expected_digits, "width {width}, value {c}");
            assert_eq!(outside.declassify(Reason::Export), expected_outside, "width {width}, value {c}");
            assert_eq!(value.outside_span(width).declassify(Reason::Export), expected_outside, "width {width}, value {c}");
        }
    }
}

#[test]
fn lane_encoding_counts_each_positive_width_column_once() {
    let widths = [0, 2, 41, 1, 3, 0, D, D + 1];
    let half = ((Q - 1) / 2) as i64;
    let values = [1, 5, half, -1, -14, 17, -half, half];
    let mut next = 0u32;
    let spans: Vec<_> = widths.into_iter().map(|width| {
        (0..width).map(|_| {
            let lane = (next / D as u32, next % D as u32);
            next += 1;
            lane
        }).collect()
    }).collect();
    let elements = (next as usize).div_ceil(D);
    let layout = Layout::new(elements, &spans).unwrap();
    let owners = Owners::new(&layout);
    let assignment = values.map(|c| Secret::new(Fq::from_i64(c)));
    let mut expected = std::vec![[Fq::ZERO; D]; elements];
    for (column, (c, width)) in values.into_iter().zip(widths).enumerate() {
        let (digits, _) = digits_by_division(c, width);
        for ((element, lane), digit) in layout.span(column).zip(digits) {
            expected[element][lane] = digit;
        }
    }
    let expected: Vec<_> = expected.into_iter().map(Rq::from_coeffs).collect();
    for threads in [1, 3] {
        let (witness, outside) = encode(&layout, &owners, &assignment, elements, threads);
        assert_eq!(witness.declassify(Reason::Export), expected);
        assert_eq!(outside.declassify(Reason::Export), Fq::reduce(2));
    }
}

/// Each value's ring element has coefficients in `{−1, 0, 1}`, zero from 41 on, that recompose its
/// centred value, so `θ` reads it back, and every value fits 41 lanes, as on 64
/// (`decodeLaneC_encodeLaneC`). `±(q − 1)/2` need digit 40.
#[test]
fn each_value_is_its_balanced_ternary_digits() {
    let values = centred_values();
    let z: Vec<Fq> = values.iter().map(|&c| Fq::from_i64(c)).collect();
    let (w, outside) = v1_digits(&z);
    assert!(outside.iter().all(|&o| o == Fq::ZERO), "every value fits 41 lanes");
    for ((&c, wb), &zb) in values.iter().zip(&w).zip(&z) {
        assert_eq!(Secret::<Rq>::from_coeffs(Secret::new(zb).lane_digits(64).0).declassify(Reason::Export), *wb, "{c}: 64 lanes hold the same digits");
        let d = wb.centred();
        assert!(d.iter().all(|t| (-1..=1).contains(t)), "{c}: a digit outside {{−1, 0, 1}}");
        assert!(d[41..].iter().all(|&t| t == 0), "{c}: digits 41 and up");
        assert_eq!(d.iter().rev().fold(0i128, |acc, &t| 3 * acc + t as i128), c as i128, "{c}: the digits recompose");
        assert_eq!(wb.theta(), Fq::from_i64(c), "{c}: θ reads it back");
        if c.unsigned_abs() == (Q - 1) / 2 {
            assert_ne!(d[40], 0, "{c}: digit 40");
        }
    }
}

/// Round 0's range sums in small integers (`range_round0`) are the sums in E: at each point `x`,
/// `Σ_y NC(c_{2y} + x(c_{2y+1} − c_{2y})) · e_{x,y}` with the verifier's `range_poly`, at `b = 1`
/// and `b = 2`. The digits are those of `centred_values` and the 9 elements of one repeated pair
/// `(d_0, d_1)`, which reach `|v| = 7` at `x = 4`. The `e_{x,y}` are random words and the centring's
/// edges `0, 1, (q ∓ 1)/2, q − 1` in each coordinate, and each pair's elements also take every edge
/// at every `(x, y)`, the largest sums among them.
#[test]
fn round0_range_sums_are_the_sums_in_e() {
    let z: Vec<Fq> = centred_values().into_iter().map(Fq::from_i64).collect();
    let (values, _) = v1_digits(&z);
    let pairs: Vec<Rq> = (-1..=1).flat_map(|d0| (-1..=1).map(move |d1| Rq::from_coeffs(core::array::from_fn(|t| Fq::from_i64([d0, d1][t % 2]))))).collect();
    let half = (Q - 1) / 2;
    let words = [0, 1, half, half + 1, Q - 1].map(Fq::reduce);
    let edges: Vec<E> = words.iter().flat_map(|&re| words.iter().map(move |&im| E { re, im })).collect();
    let random = (1..=4096u64).map(|i| {
        let w = |k: u64| Fq::reduce((i ^ k).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29) ^ k);
        E { re: w(0x5eed), im: w(0xd1e) }
    });
    let pool: Vec<E> = edges.iter().copied().chain(random).collect();
    let mut cases: Vec<(Rq, Vec<E>)> = values.iter().chain(&pairs).enumerate().map(|(k, w)| (*w, (0..5 * 32).map(|i| pool[(97 * k + i) % pool.len()]).collect())).collect();
    cases.extend(pairs.iter().flat_map(|w| edges.iter().map(|&e| (*w, std::vec![e; 5 * 32]))));
    for (w, e) in &cases {
        for b in 1..=2 {
            let points = 2 * b + 1;
            let eq: Vec<[[i64; 2]; D / 2]> = (0..points).map(|x| core::array::from_fn(|y| [e[32 * x + y].re.centre(), e[32 * x + y].im.centre()])).collect();
            let mut out = SecretVec::zeros(points);
            Secret::new(*w).range_round0(b, &eq, &mut out);
            let expected: Vec<E> = (0..points)
                .map(|x| {
                    let x_e = E::from_base(Fq::reduce(x as u64));
                    (0..32).fold(E::ZERO, |sum, y| {
                        let (c0, c1) = (E::from_base(w.coeff(2 * y)), E::from_base(w.coeff(2 * y + 1)));
                        sum + range_poly(c0 + (c1 - c0) * x_e, b) * e[32 * x + y]
                    })
                })
                .collect();
            assert_eq!(out.declassify(Reason::RoundMessage), expected, "b = {b}");
        }
    }
}

/// The edge words `0, 1, (q ∓ 1)/2, q − 1` in each coordinate.
fn edge_elements() -> Vec<E> {
    let half = (Q - 1) / 2;
    let words = [0, 1, half, half + 1, Q - 1].map(Fq::reduce);
    words.iter().flat_map(|&re| words.iter().map(move |&im| E { re, im })).collect()
}

/// Random elements of E, from a fixed seed.
fn random_elements(n: u64, seed: u64) -> impl Iterator<Item = E> {
    (1..=n).map(move |i| {
        let w = |k: u64| Fq::reduce((i ^ k ^ seed).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29) ^ k);
        E { re: w(0x5eed), im: w(0xd1e) }
    })
}

/// Rounds 1 to 5's range sums (`range_bound`) are the sums in E: with `j` bits bound, slot pair
/// `y`'s entries are `A_y = Σ_k ℓ_k · c_{2y·2^j + k}` and `B_y`, the same at `2y + 1`, for any
/// `ℓ = eq(ρ, ·)`, and at each point `x` the sum is `Σ_y NC(A_y + x(B_y − A_y)) · e_{x,y}` with the
/// verifier's `range_poly`, at `b = 1` and `b = 2` and every `j = 1, …, 5`. The digits are those of
/// `centred_values`, the 9 elements of one repeated pair `(d_0, d_1)`, and all digits 1 or all −1,
/// whose entries sum the most words. `ℓ` and `e` are random words and the centring's edges, and
/// every edge alone fills `ℓ` and `e`, so the entries' sums and the products' wraps reach their
/// largest.
#[test]
fn bound_range_sums_are_the_sums_in_e() {
    let z: Vec<Fq> = centred_values().into_iter().map(Fq::from_i64).collect();
    let (values, _) = v1_digits(&z);
    let mut digits: Vec<Rq> = (-1..=1).flat_map(|d0| (-1..=1).map(move |d1| Rq::from_coeffs(core::array::from_fn(|t| Fq::from_i64([d0, d1][t % 2]))))).collect();
    digits.extend([1, -1].map(|d| Rq::from_coeffs([Fq::from_i64(d); D])));
    let edges = edge_elements();
    let pool: Vec<E> = edges.iter().copied().chain(random_elements(4096, 0)).collect();
    // Each case: an element, `ℓ`'s 32 values (the first `2^j` are read) and `e`'s 5 · 16.
    let mut cases: Vec<(Rq, Vec<E>, Vec<E>)> = values
        .iter()
        .chain(&digits)
        .enumerate()
        .map(|(k, w)| (*w, (0..32).map(|i| pool[(89 * k + i) % pool.len()]).collect(), (0..5 * 16).map(|i| pool[(97 * k + 31 * i + 7) % pool.len()]).collect()))
        .collect();
    cases.extend(digits.iter().flat_map(|w| edges.iter().map(|&e| (*w, std::vec![e; 32], std::vec![e; 5 * 16]))));
    for (w, ell, e) in &cases {
        for j in 1..=5 {
            let width = 1 << j;
            let pairs = D / (2 * width);
            let lo: Vec<[i64; 2]> = ell[..width].iter().map(|l| [l.re.centre(), l.im.centre()]).collect();
            let entry = |t: usize| (0..width).fold(E::ZERO, |sum, k| sum + E::from_base(w.coeff(t * width + k)) * ell[k]);
            if width == 4 {
                let bound = Secret::new(*w).bind_four_digits(lo.as_slice().try_into().unwrap());
                assert_eq!(bound.map(|v| v.declassify(Reason::RoundMessage)), core::array::from_fn(entry));
            }
            for b in 1..=2 {
                let points = 2 * b + 1;
                let eq: Vec<[[u64; 3]; D / 4]> = (0..points)
                    .map(|x| {
                        core::array::from_fn(|y| {
                            let v = if y < pairs { e[16 * x + y] } else { E::ZERO };
                            [v.re.get(), v.im.get(), (v.im + v.im).get()]
                        })
                    })
                    .collect();
                let mut out = SecretVec::zeros(points);
                Secret::new(*w).range_bound(b, &lo, &eq, &mut out);
                let expected: Vec<E> = (0..points)
                    .map(|x| {
                        let x_e = E::from_base(Fq::reduce(x as u64));
                        (0..pairs).fold(E::ZERO, |sum, y| {
                            let (a0, a1) = (entry(2 * y), entry(2 * y + 1));
                            sum + range_poly(a0 + (a1 - a0) * x_e, b) * e[16 * x + y]
                        })
                    })
                    .collect();
                assert_eq!(out.declassify(Reason::RoundMessage), expected, "j = {j}, b = {b}");
            }
        }
    }
}

/// `eq_table` on any number of threads is `eqVec`'s product at every entry: entry `x` is
/// `eq_at(point, x)`, `∏_j (point_j if bit j of x, else 1 − point_j)`, for points of 0 to 7
/// variables, odd and even, on 1, 3 and 16 threads.
#[test]
fn eq_tables_are_the_products_over_the_point() {
    use crate::support::sumcheck::{eq_at, eq_table};

    let mut random = random_elements(64, 0xe9);
    for n in 0..=7 {
        let point: Vec<E> = (0..n).map(|_| random.next().unwrap()).collect();
        for threads in [1, 3, 16] {
            let table = eq_table(&point, threads);
            assert_eq!(table.len(), 1 << n);
            for (x, &entry) in table.iter().enumerate() {
                assert_eq!(entry, eq_at(&point, x), "n = {n}, threads = {threads}, x = {x}");
            }
        }
    }
}

#[cfg(feature = "compress")]
#[test]
fn direct_row_scratch_overwrites_the_active_prefix_at_each_point() {
    use crate::support::sumcheck::{eq_at, fill_eq_prefix};

    let mut rows = std::vec![E::ONE; 65_539];
    for (seed, n) in [(1, 65_539), (2, 0), (3, 17), (4, 4097), (5, 65_539)] {
        let point: Vec<_> = random_elements(17, seed).collect();
        let tail = rows[n..].to_vec();
        crate::support::par::on_large_stacks(|| fill_eq_prefix(&point, &mut rows[..n], 3));
        for (i, &actual) in rows[..n].iter().enumerate() {
            assert_eq!(actual, eq_at(&point, i));
        }
        assert_eq!(&rows[n..], tail);
    }
}

#[cfg(feature = "compress")]
#[test]
fn partial_equality_rows_match_point_evaluation_inside_and_outside_the_pool() {
    use crate::support::sumcheck::{eq_at, eq_prefix};

    let point: Vec<_> = random_elements(19, 0xed).collect();
    for len in [0, 1, 4095, 4097, 65_539] {
        let expected: Vec<_> = (0..len).map(|x| eq_at(&point, x)).collect();
        let prefix = || eq_prefix(&point, len, 3);
        assert_eq!(prefix(), expected);
        assert_eq!(crate::support::par::on_large_stacks(prefix), expected);
    }
}

/// The setup's row index lists each row's cells in the matrix's order, and its used rows end at
/// the last row with a cell. The cells are out of row order, one is repeated, and a row has none.
#[test]
fn the_row_index_lists_each_rows_cells() {
    use crate::ccs::{Cell, Rows};

    let m = 16;
    let mut random = random_elements(1 << 10, 0x3a);
    let mut word = move || random.next().unwrap().re;
    let cells = |count: u32, salt: u32, word: &mut dyn FnMut() -> Fq| -> Vec<Cell> {
        (0..count).map(|k| Cell { row: (k * 7 + 3 * salt) % (m as u32 - 1), col: (k * 5 + salt + 1) % m as u32, val: word() }).collect()
    };
    let mut private: Vec<Vec<Cell>> = (0..3).map(|l| cells(20 + 3 * l, l, &mut word)).collect();
    let twice = private[1][4];
    private[1].push(twice);
    private[2].sort_by_key(|cell| cell.row);
    let rows = Rows::new(&private, m);
    for (l, matrix) in private.iter().enumerate() {
        for j in 0..m {
            let listed: Vec<Cell> = rows.row(&private, l, j).copied().collect();
            let wanted: Vec<Cell> = matrix.iter().filter(|c| c.row as usize == j).copied().collect();
            assert_eq!(listed, wanted, "matrix {l}, row {j}");
        }
    }
    assert_eq!(rows.used(), 1 + private.iter().flatten().map(|c| c.row as usize).max().unwrap());
}

/// The challenge whose centred coefficients are `c`: its draw is `n = Σ_h (c_h + 2) 5^h` written in
/// base `q`, the inverse of `challengeOfDraw`.
fn challenge_of(c: [i64; D]) -> Challenge {
    // `n < 5^64 < 2^150`, three words.
    let mut n = [0u64; 3];
    for &ch in c.iter().rev() {
        let mut carry = (ch + 2) as u128;
        for w in &mut n {
            let t = *w as u128 * 5 + carry;
            *w = t as u64;
            carry = t >> 64;
        }
    }
    let draw: [Fq; DRAW] = core::array::from_fn(|_| {
        let mut rem = 0u128;
        for w in n.iter_mut().rev() {
            let t = (rem << 64) | *w as u128;
            *w = (t / Q as u128) as u64;
            rem = t % Q as u128;
        }
        Fq::reduce(rem as u64)
    });
    let out = Challenge::from_draw(&draw);
    assert_eq!(out.ring().centred(), c, "the draw gives the challenge");
    out
}

/// The next witness's product in small integers (`mul_challenge`) is the ring product `c · d`. The
/// challenges are all −2, all 2, all 0, ±2 alternating, one ±2 at the first or the last coefficient
/// and random draws. The digit elements are all −1, all 1, ±1 alternating, the same on the 41 digits
/// a value can need with the rest 0, one ±1 at each place, and v1's digits of `centred_values`.
#[test]
fn challenge_products_are_the_ring_products() {
    let alternating = |a: i64, b: i64| -> [i64; D] { core::array::from_fn(|t| if t % 2 == 0 { a } else { b }) };
    let one_at = |t: usize, v: i64| -> [i64; D] { core::array::from_fn(|s| if s == t { v } else { 0 }) };
    let mut coeffs = std::vec![[-2; D], [2; D], [0; D], alternating(2, -2), alternating(-2, 2)];
    coeffs.extend([(0, 2), (0, -2), (D - 1, 2), (D - 1, -2)].map(|(t, v)| one_at(t, v)));
    let mut challenges: Vec<Challenge> = coeffs.into_iter().map(challenge_of).collect();
    challenges.extend((0..32u64).map(|i| Challenge::from_draw(&core::array::from_fn(|k| Fq::reduce((5 * i + k as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))))));
    let ring = |d: [i64; D]| Rq::from_coeffs(d.map(Fq::from_i64));
    let first_41 = |d: [i64; D]| -> [i64; D] { core::array::from_fn(|t| if t < 41 { d[t] } else { 0 }) };
    let mut digits: Vec<Rq> = [[-1; D], [1; D], alternating(1, -1)].into_iter().flat_map(|d| [ring(d), ring(first_41(d))]).collect();
    digits.extend((0..D).flat_map(|t| [1, -1].map(|v| ring(one_at(t, v)))));
    let z: Vec<Fq> = centred_values().into_iter().map(Fq::from_i64).collect();
    digits.extend(v1_digits(&z).0);
    for c in &challenges {
        let rows = ChallengeRows::new(c);
        for d in &digits {
            let got = Secret::new(*d).mul_challenge(&rows).declassify(Reason::Export);
            assert_eq!(got, *c.ring() * *d, "c {:?}, d {:?}", c.ring().centred(), d.centred());
        }
    }
}

#[test]
fn boolean_copy_excludes_the_constant_column() {
    use crate::ccs::{Cell, CcsSummary, Rows, row};
    let mut private = std::vec![Vec::new(); 4];
    for row in 0..64 {
        let value = Cell { row, col: row, val: Fq::ONE };
        private[0].push(value);
        private[1].extend([Cell { row, col: 0, val: -Fq::ONE }, value]);
    }
    let summary = CcsSummary::unpadded(64, 64, std::vec![Vec::new(); 4], row::terms(), 0).unwrap();
    let mut rows = Rows::new(&private, 64);
    rows.index_boolean_columns(&private, &summary);
    assert_eq!(rows.boolean_columns, [None]);
}

#[test]
fn uniform_boolean_gate_index_requires_every_cell_of_the_block() {
    use crate::ccs::{Cell, CcsSummary, Rows, row};
    let cell = |row, col, val| Cell { row, col, val };
    let mut private = std::vec![Vec::new(); 4];
    for row in 0..385 {
        let col = 10 + row;
        private[0].push(cell(row, col, Fq::ONE));
        private[1].extend([cell(row, 0, -Fq::ONE), cell(row, col, Fq::ONE)]);
    }
    private[2].push(cell(129, 90, Fq::ONE));
    private[0][255].col += 1;
    private[1].swap(2 * 256, 2 * 256 + 1);
    private[3].push(cell(350, 10, Fq::ONE));
    let mut public = std::vec![Vec::new(); 4];
    public[1].push(cell(90, 1, Fq::ONE));
    let summary = CcsSummary::unpadded(512, 512, public, row::terms(), 1).unwrap();
    let mut rows = Rows::new(&private, 385);
    rows.index_boolean_columns(&private, &summary);
    assert_eq!(rows.boolean_columns, [Some(10), None, None, None, None, None]);
}

#[test]
fn position_lines_with_sparse_seventh_powers_match_full_polynomial_evaluation() {
    use crate::ccs::row;
    use crate::backend::merged::{Power, PositionView, position_evals};
    let mut ccs: Vec<SecretVec<E>> = (0..4).map(|i| SecretVec::new(random_elements(8, 73 + i).collect())).collect();
    let support = [true, false, false, false, false, true, false];
    for (row, s) in ccs[3].iter_mut().enumerate() {
        if !support.get(row).copied().unwrap_or(false) { *s = Secret::new(E::ZERO); }
    }
    let w = SecretVec::new(random_elements(8, 101).collect());
    let eq_hi: Vec<_> = random_elements(8, 19).collect();
    let terms: Vec<_> = row::terms().iter().map(Power::new).collect();
    let view = PositionView { f: &terms, b: 2, gamma: eq_hi[2], threads: 1, eq_lo: eq_hi[1], alpha: eq_hi[0], eq_tail: &eq_hi[3..7], w: &w, ccs: &ccs, claims: Vec::new() };
    let sparse = position_evals(&view, 9, Some(&support)).declassify(Reason::RoundMessage);
    let dense = position_evals(&view, 9, None).declassify(Reason::RoundMessage);
    assert_eq!(sparse, dense);
}

#[test]
fn one_bound_digit_range_matches_cached_extension_entries() {
    use crate::backend::merged::{Lines, range_front, range_lines};
    let eq: Vec<_> = random_elements((D / 2) as u64, 0).collect();
    for r in edge_elements().into_iter().chain(random_elements(5, 1)) {
        let lo_eq = [E::ONE - r, r];
        let lines = range_lines(&eq, &lo_eq, 5, 5, 2);
        assert!(matches!(lines, Lines::OneBound { .. }));
        let Lines::Bound(_, raw) = range_lines(&eq, &lo_eq, 5, 5, 3) else { unreachable!() };
        for shift in 0..3 {
            let digit = Secret::new(Rq::from_coeffs(core::array::from_fn(|i| Fq::from_i64(((i + shift) % 3) as i64 - 1))));
            let entries = core::array::from_fn::<_, { D / 2 }, _>(|i| {
                let low = digit.coeff(2 * i);
                Secret::<E>::from_base(low) + Secret::<E>::from_base(digit.coeff(2 * i + 1) - low) * r
            });
            let mut actual = SecretVec::zeros(5);
            range_front(&digit, 2, &lines, &mut actual);
            let expected: SecretVec<E> = raw
                .iter()
                .enumerate()
                .map(|(x, weights)| {
                    entries.as_chunks::<2>().0.iter().zip(weights).fold(Secret::new(E::ZERO), |sum, (pair, &[re, im, _])| {
                        let value = pair[0] + (pair[1] - pair[0]).scale(Fq::reduce(x as u64));
                        sum + value.ternary_range() * E { re: Fq::reduce(re), im: Fq::reduce(im) }
                    })
                })
                .collect();
            assert_eq!(actual.declassify(Reason::RoundMessage), expected.declassify(Reason::RoundMessage));
        }
    }
}

#[test]
fn four_point_ternary_range_matches_the_field_kernel() {
    use crate::backend::merged::{Lines, range_front, range_lines};
    for r in edge_elements().into_iter().chain(random_elements(4, 7)) {
        let eq: Vec<_> = (0..D).map(|i| if i % 3 == 0 { -r } else { r }).collect();
        let actual_lines = range_lines(&eq, &[E::ONE], pgl_arith::LOG_SLOTS, 4, 2);
        let reference_lines = range_lines(&eq, &[E::ONE], pgl_arith::LOG_SLOTS, 4, 1);
        assert!(matches!(actual_lines, Lines::DigitsTernary(_)));
        for a in -1..=1 {
            for b in -1..=1 {
                let digit = Secret::new(Rq::from_coeffs(core::array::from_fn(|i| Fq::from_i64(if i % 2 == 0 { a } else { b }))));
                let mut actual = SecretVec::zeros(4);
                let mut expected = SecretVec::zeros(4);
                range_front(&digit, 2, &actual_lines, &mut actual);
                range_front(&digit, 2, &reference_lines, &mut expected);
                assert_eq!(actual.declassify(Reason::RoundMessage), expected.declassify(Reason::RoundMessage));
            }
        }
    }
}

#[cfg(feature = "compress")]
#[test]
fn direct_rows_reduce_full_width_products_and_keep_the_constant_column() {
    use crate::ccs::{Cell, Rows};

    let words = [Fq::ZERO, -Fq::ONE, Fq::reduce(Q - 2), Fq::reduce(1 << 63), Fq::ONE];
    let z = words.map(Secret::new);
    let lengths = [0, 1, 1, 1, 2, 3, 4, 15, 17, 32, 33, 64, 127, 401, 2049, 0];
    let mut matrix = Vec::new();
    for (row, count) in lengths.into_iter().enumerate() {
        for i in 0..count {
            let col = [1, 1, 2, 3, 0, 4][(i + row) % 6];
            let val = [-Fq::ONE, Fq::reduce(Q - 5), Fq::ONE, Fq::ZERO][(i + row) % 4];
            matrix.push(Cell { row: row as u32, col, val });
        }
    }
    let mut unordered = matrix.clone();
    unordered.reverse();
    let matrices = [matrix, unordered];
    let index = Rows::new(&matrices, lengths.len());
    assert!(index.ordered_rows(&matrices, 1, 0, lengths.len()).is_none());
    assert_eq!(index.ordered_rows(&matrices, 0, 19, 23).unwrap().count(), 0);
    for (row, cells) in index.ordered_rows(&matrices, 0, 0, 19).unwrap().enumerate() {
        assert_eq!(cells.len(), lengths[row]);
        let expected = index.row(&matrices, 1, row).fold(Fq::ZERO, |sum, cell| {
            let x = if cell.col == 0 { Fq::ONE } else { words[cell.col as usize] };
            sum + x * cell.val
        });
        assert_eq!(Secret::matrix_row(&z, cells.iter().map(|c| (c.col, c.val))).declassify(Reason::Export), expected);
    }
}

#[cfg(feature = "compress")]
#[test]
fn repeated_row_factors_match_each_assignment_across_tile_boundaries() {
    use crate::ccs::{Cell, Rows};

    let mut cells = Vec::new();
    for row in 0..4097u32 {
        if row % 11 == 0 {
            continue;
        }
        for j in 0..[1, 17, 64, 33, 401][row as usize % 5] {
            cells.push(Cell { row, col: (row * 9 + j) % 513, val: -Fq::reduce(u64::from(j + row % 3) + 1) });
        }
    }
    let mut unordered = cells.clone();
    unordered.swap(0, cells.len() - 1);
    let matrices = [cells, unordered];
    let rows = Rows::new(&matrices, 4100);
    assert!(rows.patterned_rows(&matrices, 1, 0, 4100).is_none());
    for seed in [367, 387] {
        let z: Vec<_> = random_elements(513, seed).map(|x| Secret::new(x.re)).collect();
        for (first, end) in [(0, 2048), (2048, 4096), (4096, 4200)] {
            let tiles = rows.patterned_rows(&matrices, 0, first, end).unwrap();
            let mut count = 0;
            for (row, (cols, factors)) in (first..).zip(tiles) {
                let expected = rows.row(&matrices, 0, row).fold(Fq::ZERO, |sum, cell| {
                    let x = if cell.col == 0 { Fq::ONE } else { z[cell.col as usize].declassify(Reason::Export) };
                    sum + x * cell.val
                });
                let actual = Secret::matrix_row(&z, cols.iter().copied().zip(factors.iter().copied()));
                assert_eq!(actual.declassify(Reason::Export), expected);
                count += 1;
            }
            assert_eq!(count, end.min(4100) - first);
        }
    }
}

#[cfg(all(feature = "compress", target_arch = "x86_64"))]
#[test]
fn repeated_columns_refresh_the_witness_and_select_the_current_factors() {
    use crate::ccs::{Cell, Rows};

    let mut matrix = Vec::new();
    for row in 0..257u32 {
        if !row.is_multiple_of(9) {
            let len = if row == 55 { 513 } else { 401 };
            for i in 0..len {
                let col = if i == 0 { 0 } else { i + row / 64 };
                matrix.push(Cell { row, col, val: -Fq::reduce(u64::from(13 * i + row) + 1) });
            }
        }
    }
    let matrices = [matrix];
    let index = Rows::new(&matrices, 260);
    for seed in [449, 569] {
        let words: Vec<_> = random_elements(520, seed).map(|x| x.re).collect();
        let z: Vec<_> = words.iter().copied().map(Secret::new).collect();
        for (first, end) in [(0, 130), (130, 260)] {
            let mut out = std::vec![Secret::new(Fq::ZERO); end - first];
            let patterns = index.patterned_rows(&matrices, 0, first, end).unwrap();
            assert!(index.repeated_columns(0));
            crate::backend::direct::fill_patterned_rows(&z, patterns, &mut out, index.repeated_columns(0));
            for (row, value) in (first..end).zip(out) {
                let expected = index.row(&matrices, 0, row).fold(Fq::ZERO, |sum, cell| {
                    let x = if cell.col == 0 { Fq::ONE } else { words[cell.col as usize] };
                    sum + x * cell.val
                });
                assert_eq!(value.declassify(Reason::Export), expected);
            }
        }
    }
}

#[cfg(feature = "compress")]
#[test]
fn direct_pair_folds_preserve_secret_values_across_vector_boundaries() {
    let z: Vec<_> = random_elements(2048, 821).collect();
    let extension: Vec<_> = z.iter().copied().map(Secret::new).collect();
    let base: Vec<_> = z.iter().map(|x| Secret::new(x.re)).collect();
    for r in [E::ZERO, E::ONE, E { re: -Fq::ONE, im: -Fq::ONE }, z[0]] {
        for n in [0, 1, 15, 16, 63, 64, 65, 127, 128, 129, 511, 512, 1024] {
            let mut out = SecretVec::zeros(n);
            Secret::bind_base_pairs(&base[..2 * n], r, &mut out);
            for (&v, &[a, b]) in out.iter().zip(z.as_chunks::<2>().0) {
                assert_eq!(v.declassify(Reason::Export), E::from_base(a.re) + r.scale(b.re - a.re));
            }
            Secret::bind_extension_pairs(&extension[..2 * n], r, &mut out);
            for (&v, &[a, b]) in out.iter().zip(z.as_chunks::<2>().0) {
                assert_eq!(v.declassify(Reason::Export), a + (b - a) * r);
            }
        }
    }
}
