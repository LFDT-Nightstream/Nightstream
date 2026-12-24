use std::vec::Vec;

use pgl_arith::{D, E, Fq, Rq};
use pgl_testvec::{Case, load_json};

use crate::circuit::ccs::shape::Profile;
use crate::compress::akita::{PROTO_V2_SCHEDULES, SCHEDULES};
use crate::compress::key::{self, SEED};
use crate::compress::layout::Layout;
use crate::compress::ring::dot;
use crate::compress::weights::{self, Challenges, Use, Uses};
use crate::compress::{self, Claim, CompressError, Named, Run, claim};
use crate::folding::{self, LaneAccInstance, LaneSetup, Layout as LaneLayout};
use crate::support::backend::Secret;
use crate::support::commitment::{CommitKey, KeySource, KeySpec, commit};
use crate::tests::{e, es, fq, fqs, lane_acc_of, lane_ccs_of, rqs};

fn suite() -> Case {
    let root = Case(load_json("compress_claims/claims.json"));
    assert_eq!(root.str("schema"), "pgl-vectors/compress_claims/v1");
    root
}

#[test]
fn row_points_and_singular_challenges_match_lean() {
    let cases = suite().list("row_point_cases");
    assert_eq!(cases.len(), 14);
    for case in cases {
        let n = case.u64("row_vars") as usize;
        let omega = e(&case, "omega");
        let result = key::row_point_for(omega, n);
        if case.bool("accept") {
            let (point, scale) = result.unwrap();
            assert_eq!(point, es(&case, "point"));
            assert_eq!(scale, e(&case, "scale"));
            let scaled: Vec<_> = weights::equality(&point, 1 << n)
                .into_iter()
                .map(|x| x * scale)
                .collect();
            assert_eq!(scaled, es(&case, "scaled"));
            assert_eq!(scaled, weights::powers(omega, 1 << n));
        } else {
            assert_eq!(e(&case, "scale"), E::ZERO);
            assert_eq!(result, Err(CompressError::Challenge));
        }
    }
}

fn extension([re, im]: [u64; 2]) -> E {
    E {
        re: fq(re),
        im: fq(im),
    }
}

fn families(case: &Case) -> Vec<[E; D]> {
    case.e_lists("named")
        .into_iter()
        .map(|row| {
            let lanes: [[u64; 2]; D] = row.try_into().unwrap();
            lanes.map(extension)
        })
        .collect()
}

fn named_values(case: &Case, setup: &LaneSetup, r: &[E], u: &Rq) -> Named {
    let w = rqs(case, "witness");
    let constant = claim::constant_column(setup, r);
    assert_eq!(constant, es(case, "constant"));
    for (m, cells) in setup.private_matrices().iter().enumerate() {
        assert_eq!(claim::ConstantColumn::new(cells).at(r), constant[m]);
        assert_ne!(constant[m], E::ZERO);
    }
    let carried = folding::claims(setup, u, |j| w[j], r, 1);
    assert_eq!(carried, rqs(case, "carried"));
    let secret: Vec<_> = carried.into_iter().map(Secret::new).collect();
    let zero = claim::at_zero(&constant, u, &secret);
    assert_eq!(zero, rqs(case, "at_zero"));
    assert_eq!(zero, claim::claims(setup, r, |j| w[j]));
    let actual = claim::named(r, constant.len(), &zero);
    let expected = families(case);
    assert_eq!(actual.eval_k, expected[0]);
    assert_eq!(actual.eval_a, expected[1..]);
    actual
}

fn check_running(case: &Case, run: &Run<'_>) -> Named {
    let acc = run.running().unwrap();
    let scale = run.scale(acc);
    assert_eq!(scale, e(case, "scale"));
    let honest = named_values(case, run.setup(), acc.r(), acc.u());
    let x = rqs(case, "at_zero");
    let cases = case.list("checks");
    assert_eq!(cases.len(), 6);
    for test in cases {
        let mut named = honest.clone();
        let (mut target, mut u) = (*acc.e(), *acc.u());
        let mutation = test.str("mutation");
        match mutation {
            "honest" => {}
            "eval_k" => named.eval_k[0] += E::ONE,
            "eval_a" => named.eval_a[1][47] += E::ONE,
            "x0" => {
                named.eval_k = core::array::from_fn(|h| E {
                    re: x[0].coeff(h),
                    im: x[1].coeff(h),
                })
            }
            "e" => target += Rq::ONE,
            "u" => u += Rq::ONE,
            _ => panic!("unexpected mutation {mutation}"),
        }
        let input = LaneAccInstance::new(
            acc.cm().to_vec(),
            acc.r().to_vec(),
            acc.generators().clone(),
            acc.y().to_vec(),
            acc.beta().to_vec(),
            target,
            u,
        );
        assert_eq!(test.bool("accept"), mutation == "honest");
        assert_eq!(
            claim::check(run.setup(), &input, scale, &named),
            test.bool("accept"),
            "{mutation}"
        );
    }
    honest
}

fn check_fresh(case: &Case, setup: &LaneSetup) -> Named {
    let rho = es(case, "rho");
    let honest = named_values(case, setup, &rho, &Rq::ONE);
    let cases = case.list("checks");
    assert_eq!(cases.len(), 5);
    for test in cases {
        let mut named = honest.clone();
        let mut state = fqs(case, "state");
        let mut value = e(case, "value");
        let mutation = test.str("mutation");
        match mutation {
            "honest" => {}
            "value" => value += E::ONE,
            "eval_k" => named.eval_k[0] += E::ONE,
            "eval_a" => named.eval_a[2][0] += E::ONE,
            "state" => state[0] += Fq::ONE,
            _ => panic!("unexpected mutation {mutation}"),
        }
        let actual = claim::fresh_value(
            setup,
            &state,
            &es(case, "alpha"),
            e(case, "gamma"),
            &rho,
            &named,
        );
        assert_eq!(test.bool("accept"), mutation == "honest");
        assert_eq!(actual == value, test.bool("accept"), "{mutation}");
    }
    honest
}

fn challenges(case: &Case) -> Challenges {
    Challenges {
        taus: fqs(case, "taus").try_into().unwrap(),
        omega: e(case, "omega"),
        delta: e(case, "delta"),
        mu: e(case, "mu"),
        psi: es(case, "psi").try_into().unwrap(),
        xi: es(case, "xi"),
        lambda: es(case, "lambda"),
        beta: es(case, "beta"),
    }
}

fn check_uses(
    case: &Case,
    layout: &Layout,
    claims: &[Claim<'_>],
    ch: &Challenges,
    uses: &Uses<'_>,
) {
    let zeta = es(case, "zeta");
    assert_eq!(uses.form.as_slice(), es(case, "lane_form"));
    let mut without_counts = layout.clone();
    for cells in &mut without_counts.cells {
        cells.table = None;
    }
    for kind in ["batch", "distinct"] {
        let expected = case.sub(kind);
        let records = expected.list("uses");
        let points: Vec<_> = records.iter().map(|u| es(u, "point")).collect();
        let inputs = Uses {
            form: uses.form,
            claims: records
                .iter()
                .zip(&points)
                .map(|(u, point)| Use {
                    point,
                    coefficient: e(u, "coefficient"),
                    blocks: u.u64("blocks") as usize,
                })
                .collect(),
        };
        assert_eq!(inputs.claims.len(), 3);
        if kind == "batch" {
            assert_eq!(uses.claims.len(), inputs.claims.len());
            for (a, b) in uses.claims.iter().zip(&inputs.claims) {
                assert_eq!(
                    (a.coefficient, a.point, a.blocks),
                    (b.coefficient, b.point, b.blocks)
                );
            }
        }
        assert_eq!(key::block_weights(&inputs), es(&expected, "block_weights"));
        assert_eq!(key::weight_at(&inputs, &zeta), e(&expected, "key_weight"));
        let terms = es(&expected, "eval_k_terms");
        assert_eq!(terms.len(), 3);
        for (i, term) in terms.into_iter().enumerate() {
            let single = Uses {
                form: uses.form,
                claims: std::vec![inputs.claims[i]],
            };
            assert_eq!(
                weights::closed_part(&claims[i..=i], &without_counts, ch, &single, &[]).unwrap(),
                term
            );
        }
    }
}

fn check_batch(case: &Case, runs: &[Run<'_>], points: &[Vec<E>], named: [Named; 3]) {
    let claims = compress::claims(runs, &points[1..]);
    assert_eq!(claims.len(), 3);
    assert_eq!(claims[0].point, points[0]);
    assert_eq!(claims[0].table, Some(case.u64("bound")));
    let ch = challenges(case);
    assert_eq!(
        compress::claimed_sum(&claims, &named, &ch),
        e(case, "claimed_sum")
    );

    let rank = claims[0].kappa();
    let schedule = if rank == 17 {
        &SCHEDULES[0]
    } else {
        &PROTO_V2_SCHEDULES[0]
    };
    let shape: Vec<_> = claims.iter().map(|c| (4, c.table)).collect();
    let layout = Layout::new_for(&shape, schedule).unwrap();
    assert_eq!(layout.row_vars, case.u64("row_vars") as usize);
    assert_eq!(layout.row_vars, key::row_vars_for(rank));
    let rho = es(case, "rho");
    let uses = Uses::new(&layout, &ch, &rho);
    check_uses(case, &layout, &claims, &ch, &uses);

    let words: Vec<_> = case.word_lists("key").into_iter().flatten().collect();
    let folded = key::fold_rows(&words, 4 * D, &weights::powers(ch.omega, rank));
    let cells: Vec<_> = folded.iter().copied().map(key::extension).collect();
    assert_eq!(cells, es(case, "folded"));
    let key_part = weights::key_part(&uses, &cells);
    let matrix = weights::matrix_part(&claims, &ch, &uses);
    let closed = weights::closed_part(&claims, &layout, &ch, &uses, &rho).unwrap();
    assert_eq!(key_part, e(case, "key_part"));
    assert_eq!(matrix, e(case, "matrix_pass"));
    assert_eq!(closed, e(case, "closed_part"));
    let (chunks, tails) = weights::table(&claims, &layout, &ch, &folded, &mut [], &[]).unwrap();
    assert!(tails.is_empty());
    let mut g: Vec<_> = chunks.into_iter().flatten().collect();
    assert_eq!(g.len(), layout.witness_len);
    assert!(g.len() <= 1 << rho.len());
    g.resize(1 << rho.len(), E::ZERO);
    assert_eq!(g, es(case, "g"));
    let total = dot(&g, &weights::equality(&rho, g.len()));
    assert_eq!(total, e(case, "g_at_rho"));
    assert_eq!(total, key_part + matrix + closed);
}

#[test]
fn compression_claims_and_weights_match_lean() {
    let root = suite();
    let running = root.list("claim_check_cases");
    let fresh = root.list("fresh_check_cases");
    let batches = root.list("key_weight_cases");
    assert_eq!((running.len(), fresh.len(), batches.len()), (2, 2, 2));
    for (i, profile) in [Profile::V1, Profile::V2_RADIX7_KEY28]
        .into_iter()
        .enumerate()
    {
        let (r, f, batch) = (&running[i], &fresh[i], &batches[i]);
        for case in [r, f, batch] {
            assert_eq!(case.u64("kappa"), u64::from(profile.kappa));
        }
        let layout = LaneLayout::from_spans_radix(
            8,
            4,
            profile.field_digits(),
            profile.digit_radix(),
            7,
            &[],
        )
        .unwrap();
        let setup =
            LaneSetup::new(lane_ccs_of(&root), layout, profile, KeySpec::Seed(SEED)).unwrap();
        let key = CommitKey::new(
            profile.kappa as usize,
            4,
            KeySource::Explicit(rqs(batch, "key")),
        )
        .unwrap();
        let acc = lane_acc_of(&r.sub("acc"));
        let empty = LaneAccInstance::zero(setup.verifier_key().shape());
        let w = rqs(r, "witness");
        assert_eq!(commit(&key, |j| w[j]), acc.cm());
        let w1 = rqs(f, "witness");
        let cm = commit(&key, |j| w1[j]);
        let state = fqs(f, "state");
        let runs = [
            Run::of_setup(&setup, 2, &acc, &cm, &state).unwrap(),
            Run::of_setup(&setup, 1, &empty, &cm, &state).unwrap(),
        ];
        let first = check_running(r, &runs[0]);
        let second = check_fresh(f, &setup);
        let points: Vec<Vec<E>> = batch
            .e_lists("points")
            .into_iter()
            .map(|p| p.into_iter().map(extension).collect())
            .collect();
        assert_eq!(points[1], es(f, "rho"));
        let last = &points[2];
        let third = claim::named(last, 4, &claim::claims(&setup, last, |j| w1[j]));
        check_batch(batch, &runs, &points, [first, second, third]);
    }
}
