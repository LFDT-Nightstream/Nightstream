use std::vec;
use std::vec::Vec;

use pgl_arith::{D, Fq};
use pgl_testvec::{Case, RawCell, load_json};

use super::{es, fq, fqs, lane_ccs_of, rqs};
use crate::circuit::ccs::builder::{ExecuteError, Row, StepBuilder};
use crate::circuit::ccs::shape::{Profile, ShapeError, StepShape};
use crate::circuit::ccs::{Ccs, CcsSummary, Cell, combine, public_term, row};
use crate::circuit::fprime::package::check_application_rows;
use crate::folding::{Layout, Owners, encode};
use crate::support::backend::{Reason, Secret};

fn cases() -> Vec<Case> {
    let file = Case(load_json("ccs/ccs.json"));
    assert_eq!(file.str("schema"), "pgl-vectors/ccs/v1");
    let cases = file.list("cases");
    assert_eq!(cases.len(), 4);
    cases
}

fn nightstream() -> Case {
    cases()
        .into_iter()
        .find(|c| c.str("name") == "nightstream")
        .unwrap()
}

fn cell(c: &RawCell) -> Cell {
    Cell {
        row: c.row,
        col: c.col,
        val: fq(c.val),
    }
}

fn check_rows(ccs: &Ccs, assignment: &Case, expected: bool) {
    let z = fqs(assignment, "z");
    let terms = ccs.summary().terms();
    let n = 1usize << ccs.summary().log_rows();
    let mut products = vec![vec![Fq::ZERO; ccs.matrices().len()]; n];
    for (l, cells) in ccs.matrices().iter().enumerate() {
        for cell in cells {
            products[cell.row as usize][l] += cell.val * z[cell.col as usize];
        }
    }
    let rows: Vec<_> = products.iter().map(|y| combine(terms, y)).collect();
    assert_eq!(assignment.bool("sat"), expected);
    assert_eq!(rows.iter().all(|&x| x == Fq::ZERO), expected);
    if !expected {
        assert_eq!(rows, fqs(assignment, "rows"));
    }

    let mut sorted = ccs.matrices().to_vec();
    for matrix in &mut sorted {
        matrix.sort_by_key(|cell| cell.row);
    }
    let secret: Vec<_> = z.into_iter().map(Secret::new).collect();
    assert_eq!(
        check_application_rows(&sorted, terms, &secret, n, 1).verdict(),
        expected
    );
}

fn check_encoding(case: &Case, z: &[Fq]) {
    let mut spans = vec![Vec::new()];
    spans.extend((1..z.len() as u32).map(|c| (0..D as u32).map(|t| (c, t)).collect::<Vec<_>>()));
    let layout = Layout::new(z.len(), &spans).unwrap();
    let secret: Vec<_> = z.iter().copied().map(Secret::new).collect();
    let (encoded, outside) = encode(&layout, &Owners::new(&layout), &secret, z.len(), 1);
    assert_eq!(outside.declassify(Reason::Export), Fq::ZERO);
    let witness = encoded.declassify(Reason::Export);
    assert_eq!(witness, rqs(case, "encoded"));
    assert!(case.bool("round_trip"));
    assert_eq!(layout.decode(&witness), z);
}

#[test]
fn sparse_ccs_matches_lean() {
    for case in cases() {
        let name = case.str("name");
        let ccs = lane_ccs_of(&case);
        let words = case.words("ccs_words");
        assert_eq!(
            ccs.words().map(Fq::get).collect::<Vec<_>>(),
            words,
            "{name}"
        );
        assert_eq!(ccs.word_count(), words.len());
        let bytes: Vec<_> = words.into_iter().flat_map(u64::to_le_bytes).collect();
        assert_eq!(ccs.to_bytes(), bytes);
        assert_eq!(Ccs::from_bytes(&bytes).unwrap(), ccs);

        let z = fqs(&case, "z");
        assert_eq!(z.len(), ccs.assignment_len());
        assert_eq!(z[0], Fq::ONE);
        check_encoding(&case, &z);
        check_rows(&ccs, &case, true);
        let rejects = case.list("rejects");
        assert_eq!(rejects.len(), z.len());
        for (col, reject) in rejects.iter().enumerate() {
            let mut changed = z.clone();
            changed[col] += Fq::ONE;
            assert_eq!(reject.u64("column"), col as u64);
            assert_eq!(fqs(reject, "z"), changed);
            check_rows(&ccs, reject, false);
        }

        let (summary, private, _) = ccs.into_parts();
        let app = case.app("app");
        let public = app
            .matrices
            .iter()
            .map(|cells| {
                cells
                    .iter()
                    .filter(|c| (1..=2 * app.w).contains(&(c.col as usize)))
                    .map(cell)
                    .collect()
            })
            .collect();
        assert_eq!(
            summary,
            CcsSummary::unpadded(app.rows, app.cols, public, summary.terms().to_vec(), app.w)
                .unwrap()
        );
        assert_eq!(u64::from(summary.degree()), case.u64("degree"));
        let point = es(&case, "u");
        assert_eq!(point.len(), summary.log_rows() as usize);
        let values: Vec<_> = summary
            .public_cells()
            .iter()
            .map(|cells| public_term(cells, &point, &z[1..1 + 2 * app.w]))
            .collect();
        assert_eq!(values, es(&case, "pub_val"), "{name}");
        let priv_ccs = case.app("priv_ccs");
        let expected: Vec<Vec<_>> = priv_ccs
            .matrices
            .iter()
            .map(|m| m.iter().map(cell).collect())
            .collect();
        assert_eq!(private, expected, "{name}");
    }
}

#[test]
fn step_builder_computes_the_seventh_degree_assignment() {
    let case = nightstream();
    let z = fqs(&case, "z");
    let mut builder = StepBuilder::new(Row, 2, 1);
    let inputs = builder.input_state();
    let t = builder.private_inputs()[0];
    builder.assert_mul(t, Fq::ONE, inputs[0]);
    let product = builder.mul(inputs[0], inputs[1]);
    let power = builder.pow7(inputs[0]);
    let circuit = builder.finish(&[product + power, t + Fq::ONE]).unwrap();
    assert_eq!(
        circuit.ccs().summary().terms(),
        lane_ccs_of(&case).summary().terms()
    );
    let assignment = circuit.execute(&z[1..3], &[Secret::new(z[5])]).unwrap();
    assert_eq!(assignment.declassify(Reason::Export), z);
    assert!(matches!(
        circuit.execute(&z[1..3], &[Secret::new(z[5] + Fq::ONE)]),
        Err(ExecuteError::Unsatisfied)
    ));
}

#[test]
fn registered_profiles_match_parameter_words() {
    let ccs = lane_ccs_of(&nightstream());
    assert_eq!(ccs.summary().terms(), row::terms());
    for (profile, path, m) in [
        (Profile::V1, "params/v1.json", 1 << 19),
        (
            Profile::V2_RADIX7_KEY28,
            "params/v2_key28.json",
            1 << Profile::KEY28_LOG_ELEMENTS,
        ),
    ] {
        let summary = ccs.summary().clone().pad_rows(D * m).unwrap();
        let shape = StepShape::new(&summary, &profile).unwrap();
        assert_eq!(shape.profile(), profile);
        assert_eq!(
            shape.param_words().as_slice(),
            Case(load_json(path)).words("words").as_slice()
        );
        assert_eq!((shape.m(), shape.ellz(), shape.state_width()), (m, 3, 2));
        assert_eq!((shape.s(), shape.degree(), shape.kh()), (4, 7, 8));
    }
}

#[test]
fn raw_step_shape_checks_each_profile_field() {
    let ccs = lane_ccs_of(&nightstream());
    let v1 = Profile::V1;
    let small = ccs.summary().clone().pad_rows(D).unwrap();
    assert_eq!(StepShape::new(&small, &v1), Err(ShapeError::LaneRows(6)));
    let summary = small.pad_rows(2 * D).unwrap();
    for p in [
        v1.with_kappa(1),
        v1.with_nc_b(1),
        v1.with_max_folds(1),
        v1.with_max_folds(1 << 16),
    ] {
        assert_eq!(StepShape::new(&summary, &p).unwrap().profile(), p);
    }
    for (p, err) in [
        (v1.with_kappa(0), ShapeError::Kappa(0)),
        (v1.with_kappa(18), ShapeError::Kappa(18)),
        (v1.with_nc_b(0), ShapeError::Range(0)),
        (v1.with_nc_b(3), ShapeError::Range(3)),
        (v1.with_nc_b(5), ShapeError::Range(5)),
        (v1.with_max_folds(0), ShapeError::MaxFolds(0)),
        (v1.with_max_folds(65537), ShapeError::MaxFolds(65537)),
        (v1.with_op_bound(26), ShapeError::OpBound(26)),
        (v1.with_op_bound(28), ShapeError::OpBound(28)),
        (v1.with_op_bound(127), ShapeError::OpBound(127)),
        (v1.with_op_bound(129), ShapeError::OpBound(129)),
    ] {
        assert_eq!(StepShape::new(&summary, &p), Err(err));
    }
}
