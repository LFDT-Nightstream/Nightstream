//! The built-in applications against Lean's blocks (`vectors/reference_apps/apps.json`):
//! `counterBlock` and `inverseBlock` of `Proofs/Circuits/Assembly/ReferenceApps.lean`, and
//! `chainApp.block` of `Proofs/Circuits/Assembly/ChainApp.lean`.

use std::vec;
use std::vec::Vec;

use pgl_arith::Fq;
use pgl_testvec::{Case, load_json};

use super::fqs;
use crate::circuit::apps::{chain, counter, inverse};
use crate::circuit::ccs::builder::{ExecuteError, StepCircuit};
use crate::circuit::ccs::{Ccs, combine};
use crate::circuit::fprime::package::check_application_rows;
use crate::support::backend::{Reason, Secret};

const W: usize = chain::STATE_WIDTH;

fn apps() -> Vec<(Case, StepCircuit)> {
    let file = Case(load_json("reference_apps/apps.json"));
    assert_eq!(file.str("schema"), "pgl-vectors/reference_apps/v1");
    assert_eq!(file.u64("state_width"), W as u64);
    let circuits = [
        ("counter", counter::circuit()),
        ("inverse", inverse::circuit()),
        ("chain", chain::circuit()),
    ];
    let cases = file.list("apps");
    assert_eq!(cases.len(), circuits.len());
    cases
        .into_iter()
        .zip(circuits)
        .map(|(case, (name, circuit))| {
            assert_eq!(case.str("name"), name);
            (case, circuit)
        })
        .collect()
}

fn secrets(case: &Case, key: &str) -> Vec<Secret<Fq>> {
    fqs(case, key).into_iter().map(Secret::new).collect()
}

fn row_values(ccs: &Ccs, z: &[Fq]) -> Vec<Fq> {
    let n = 1usize << ccs.summary().log_rows();
    let mut products = vec![vec![Fq::ZERO; ccs.matrices().len()]; n];
    for (l, cells) in ccs.matrices().iter().enumerate() {
        for cell in cells {
            products[cell.row as usize][l] += cell.val * z[cell.col as usize];
        }
    }
    products
        .iter()
        .map(|y| combine(ccs.summary().terms(), y))
        .collect()
}

fn holds(ccs: &Ccs, z: &[Fq]) -> bool {
    let n = 1usize << ccs.summary().log_rows();
    let secret: Vec<_> = z.iter().copied().map(Secret::new).collect();
    check_application_rows(ccs.matrices(), ccs.summary().terms(), &secret, n, 1).verdict()
}

#[test]
fn reference_apps_match_lean() {
    for (case, circuit) in apps() {
        let name = case.str("name");
        let ccs = circuit.ccs();
        let words = case.words("ccs_words");
        assert_eq!(
            ccs.words().map(Fq::get).collect::<Vec<_>>(),
            words,
            "{name}"
        );
        assert_eq!(ccs.word_count(), words.len(), "{name}");
        let bytes: Vec<_> = words.into_iter().flat_map(u64::to_le_bytes).collect();
        assert_eq!(ccs.to_bytes(), bytes, "{name}");
        assert_eq!(ccs.assignment_len() as u64, case.u64("size"), "{name}");

        let steps = case.list("steps");
        assert!(steps.len() >= 2, "{name}");
        let mut state = fqs(&steps[0], "inputs");
        for step in &steps {
            let inputs = fqs(step, "inputs");
            assert_eq!(inputs, state, "{name}");
            let z = circuit
                .execute(&inputs, &secrets(step, "private_inputs"))
                .unwrap()
                .declassify(Reason::Export);
            assert_eq!(z, fqs(step, "assignment"), "{name}");
            state = fqs(step, "outputs");
            assert_eq!(z[1 + W..=2 * W], state[..], "{name}");
            assert!(row_values(ccs, &z).iter().all(|&x| x == Fq::ZERO), "{name}");
            assert!(holds(ccs, &z), "{name}");
        }

        let first = fqs(&steps[0], "assignment");
        let rejects = case.list("rejects");
        let mut columns = Vec::new();
        for reject in &rejects {
            let z = fqs(reject, "assignment");
            if reject.has("column") {
                let column = reject.u64("column") as usize;
                let mut changed = first.clone();
                changed[column] += Fq::ONE;
                assert_eq!(z, changed, "{name}");
                columns.push(column);
            } else {
                let refused =
                    circuit.execute(&fqs(reject, "inputs"), &secrets(reject, "private_inputs"));
                assert!(matches!(refused, Err(ExecuteError::Unsatisfied)), "{name}");
            }
            assert!(!reject.bool("sat"), "{name}");
            let rows = row_values(ccs, &z);
            assert_eq!(rows, fqs(reject, "rows"), "{name}");
            assert!(rows.iter().any(|&x| x != Fq::ZERO), "{name}");
            assert!(!holds(ccs, &z), "{name}");
        }
        assert!((1 + W..=2 * W).all(|c| columns.contains(&c)), "{name}");
    }
}

#[test]
fn inverse_refuses_private_inputs_that_are_not_inverses() {
    let (case, circuit) = apps()
        .into_iter()
        .find(|(case, _)| case.str("name") == "inverse")
        .unwrap();
    let step = &case.list("steps")[0];
    let (inputs, private) = (fqs(step, "inputs"), fqs(step, "private_inputs"));
    let (a, b) = (private[0], private[1]);
    let run = |a: Fq, b: Fq| circuit.execute(&inputs, &[Secret::new(a), Secret::new(b)]);
    assert!(run(a, b).is_ok());
    for (a, b) in [
        (Fq::ZERO, Fq::ZERO),
        (Fq::ZERO, b),
        (a, Fq::ZERO),
        (a, b + Fq::ONE),
        (b, b),
    ] {
        assert!(matches!(run(a, b), Err(ExecuteError::Unsatisfied)));
    }

    let refused: Vec<_> = case
        .list("rejects")
        .iter()
        .filter(|reject| !reject.has("column"))
        .map(|reject| fqs(reject, "private_inputs"))
        .collect();
    assert!(refused.iter().any(|p| p[0] == Fq::ZERO));
    assert!(
        refused
            .iter()
            .any(|p| p[0] != Fq::ZERO && p[0] * p[1] != Fq::ONE)
    );
}
