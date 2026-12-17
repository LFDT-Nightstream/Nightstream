//! A `Row::RankOne` lowers as its Lean `Expr` (`directConstraint`).
//!
//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/nightstream/tests/nebula/rank_one.rs`
//! (Apache-2.0; see `NOTICE`).
//! SPEC.md sections, Lean names and paths in this file are that repository's at that commit.

use std::num::NonZeroUsize;

use super::*;
use crate::nebula::live::application_rows;
use crate::nebula::words::Layout;
use crate::nebula::{
    batched_slots, pack_regions, Application, Geometry, Memory, R1csApplication, RowRelation, SharedColumns, Size,
    Transition, View,
};
use crate::{
    ColumnFamilySpec, ColumnRegistry, ColumnWidth, ContinuityCatalog, ContinuityGroup, ContinuityLink, MemoryCatalog,
    MemoryKind, MemoryPortActivation, MemoryPortKind, MemoryPortSpec, MemorySpec,
};

/// Distinct nonzero words, one for each variable below `count`.
fn assignment(seed: u64, count: usize) -> Vec<F> {
    (0..count as u64)
        .map(|index| {
            F::from_u64(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (index + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9))
        })
        .collect()
}

fn eval(expression: &Expr, values: &[F]) -> F {
    match expression {
        Expr::Var(variable) => values[variable.index()],
        Expr::Const(value) => *value,
        Expr::Add(left, right) => eval(left, values) + eval(right, values),
        Expr::Mul(left, right) => eval(left, values) * eval(right, values),
    }
}

/// `C - A · B` of a rank-one row at `values`. `directConstraint` writes an
/// affine `Expr` `e` as `e · 1 = 0`, whose residual is `-e`; every other row has
/// the residual `e`. Either way the row holds exactly where `e` is zero.
fn residual((a, b, c): &Sides, values: &[F]) -> F {
    let value = |form: &Affine| {
        form.terms()
            .iter()
            .fold(form.constant_term(), |sum, (variable, coefficient)| {
                sum + *coefficient * values[variable.index()]
            })
    };
    value(c) - value(a) * value(b)
}

fn var(index: usize) -> Expr {
    Expr::Var(Variable(index))
}

/// Empty sides, repeated and cancelling terms, zero coefficients, constant
/// words, affine words, and product words that need the generic lowering.
fn edge_forms() -> Vec<[Vec<(Expr, F)>; 3]> {
    let [x, y, w, u] = [4, 5, 6, 7].map(var);
    let f = F::from_u64;
    vec![
        [
            vec![(x.clone(), f(2)), (y.clone(), f(3))],
            vec![(w.clone(), F::ONE)],
            vec![(u.clone(), F::ONE)],
        ],
        [
            vec![],
            vec![(x.clone(), F::ONE), (y.clone(), f(5))],
            vec![(w.clone(), f(7))],
        ],
        [vec![(x.clone(), F::ONE)], vec![], vec![(y.clone(), F::ONE)]],
        [vec![], vec![], vec![(x.clone(), F::NEG_ONE)]],
        [vec![(x.clone(), F::ONE)], vec![(y.clone(), F::ONE)], vec![]],
        [vec![], vec![], vec![]],
        [
            vec![(x.clone(), F::ONE), (x.clone(), F::NEG_ONE)],
            vec![(y.clone(), f(2)), (y.clone(), f(3))],
            vec![(w.clone(), F::ZERO)],
        ],
        [
            vec![(Expr::constant(1), f(4)), (x.clone(), F::ONE)],
            vec![(Expr::constant(0), f(9))],
            vec![(Expr::constant(1), F::ONE)],
        ],
        [
            vec![(x.clone() + Expr::constant(2), f(3))],
            vec![(y.clone(), F::ONE)],
            vec![(Expr::constant(3) * w.clone(), F::ONE)],
        ],
        [vec![], vec![(Expr::constant(2) * u.clone(), F::ONE)], vec![]],
        [vec![(x.clone() * y.clone(), F::ONE)], vec![(w.clone(), F::ONE)], vec![]],
        [vec![], vec![(x.clone() * y.clone(), F::ONE)], vec![(w.clone(), F::ONE)]],
        [vec![(x, F::ONE)], vec![], vec![(y * w, F::NEG_ONE)]],
    ]
}

#[test]
fn a_rank_one_row_lowers_as_its_expr() {
    for forms in edge_forms() {
        let row = Row::RankOne(forms);
        let expression = row.expr();
        assert_eq!(row.rank_one(), rank_one_row(&expression));
        let sides = row.sides();
        assert_eq!(
            sides.is_some(),
            Row::Expr(expression.clone()).sides().is_some(),
            "{expression:?}"
        );
        for seed in 1..4 {
            let values = assignment(seed, 8);
            let value = eval(&expression, &values);
            for sides in [sides.clone(), Row::Expr(expression.clone()).sides()]
                .into_iter()
                .flatten()
            {
                let residual = residual(&sides, &values);
                assert!(residual == value || residual == -value, "{expression:?}");
            }
        }
    }
}

const ONE: usize = 0;
const BEFORE: usize = 1;
const AFTER: usize = 2;
const VALUE: usize = 3;

fn registry() -> ColumnRegistry {
    ColumnRegistry::new([ColumnFamilySpec {
        region: "counter",
        start: 0,
        len: 4,
        name: "words".into(),
        role: "test",
        width: ColumnWidth::U32,
    }])
    .unwrap()
}

/// A ROM read port and a RAM write port at `BEFORE`, and one link.
fn application(rows: usize, shared: Vec<usize>) -> R1csApplication<u32> {
    let f = F::from_u64;
    let relation = RowRelation {
        rows: vec![
            [
                vec![(AFTER, F::ONE), (BEFORE, -F::ONE), (ONE, -F::ONE)],
                vec![(ONE, F::ONE)],
                vec![],
            ],
            [vec![], vec![(VALUE, F::ONE), (BEFORE, f(2))], vec![(AFTER, f(3))]],
            [vec![(VALUE, F::ONE)], vec![], vec![(BEFORE, F::ONE), (BEFORE, -F::ONE)]],
            [vec![], vec![], vec![]],
            [
                vec![(VALUE, F::ONE), (VALUE, F::ONE)],
                vec![(BEFORE, F::ONE), (ONE, f(5))],
                vec![(AFTER, F::ZERO)],
            ],
            [vec![(4, F::ONE)], vec![(4, F::ONE)], vec![(5, F::ONE)]],
            [vec![(VALUE, F::ONE)], vec![(4, F::ONE)], vec![(5, F::ONE)]],
        ],
        width: 6,
        one: ONE,
        range_checks: Vec::new(),
    };
    let port = |kind| MemoryPortSpec {
        address_columns: vec![BEFORE],
        value_column: VALUE,
        kind,
        activation: MemoryPortActivation::Always,
    };
    let catalog = MemoryCatalog::new(
        [
            MemorySpec {
                id: 0,
                kind: MemoryKind::Rom,
                ports: vec![port(MemoryPortKind::Read)],
            },
            MemorySpec {
                id: 1,
                kind: MemoryKind::Ram,
                ports: vec![port(MemoryPortKind::Write {
                    value_before_column: None,
                })],
            },
        ],
        &registry(),
    )
    .unwrap();
    let continuity = ContinuityCatalog::new(
        [ContinuityGroup {
            name: "count",
            role: "test",
            links: vec![ContinuityLink {
                previous_step_column: AFTER,
                next_step_column: BEFORE,
            }],
        }],
        &registry(),
    )
    .unwrap();
    let (regions, _) = pack_regions(
        catalog
            .entries()
            .iter()
            .map(|memory| (memory.id, memory.kind, vec![2])),
    )
    .unwrap();
    let count = NonZeroUsize::new(rows).unwrap();
    R1csApplication::with_shared(
        relation,
        &continuity,
        &catalog,
        Size {
            geometry: geometry(rows),
            rows: count,
            regions,
            slots: batched_slots(&catalog, &[vec![0], vec![1]], count).unwrap(),
        },
        SharedColumns {
            columns: shared,
            rows: NonZeroUsize::new(2).unwrap(),
        },
    )
    .unwrap()
}

fn geometry(rows: usize) -> Geometry {
    Geometry::new(2, 2, 2 * rows, 1, 1).unwrap()
}

/// The application with each row as its `Expr`, as the rows were before
/// `Row::RankOne`.
struct AsExprs<A>(A);

impl<A: Application> Application for AsExprs<A> {
    type Input = A::Input;
    type State = A::State;
    type Error = A::Error;

    fn width(&self) -> usize {
        self.0.width()
    }

    fn aux(&self) -> usize {
        self.0.aux()
    }

    fn port_count(&self) -> usize {
        self.0.port_count()
    }

    fn words(&self, state: &A::State) -> Vec<u64> {
        self.0.words(state)
    }

    fn rows(&self, view: &View) -> Result<Vec<Row>, crate::Error> {
        Ok(self
            .0
            .rows(view)?
            .iter()
            .map(|row| row.expr().into())
            .collect())
    }

    fn step(&self, state: &A::State, input: &A::Input, memory: &Memory) -> Result<Transition<A::State>, A::Error> {
        self.0.step(state, input, memory)
    }
}

/// SPEC.md section 7.6: the rank-one rows of one row, of linked rows, and of
/// a short final group of shared columns, with a read-only port, have the
/// value of their `Expr` rows on every assignment tried.
#[test]
fn an_r1cs_application_lowers_as_its_exprs() {
    for (rows, shared) in [(1, Vec::new()), (2, Vec::new()), (3, vec![4, 5])] {
        let app = application(rows, shared);
        let geometry = geometry(rows);
        let words = Layout::new(&geometry, app.width(), app.aux()).count();
        let new = application_rows(&geometry, &app).unwrap();
        let old = application_rows(&geometry, &AsExprs(app)).unwrap();
        assert_eq!(new.len(), old.len());
        for seed in 1..4 {
            let values = assignment(seed, 4 + words);
            for ([a, b, c], [d, e, f]) in new.iter().zip(&old) {
                let new = residual(&(a.clone(), b.clone(), c.clone()), &values);
                let old = residual(&(d.clone(), e.clone(), f.clone()), &values);
                assert!(new == old || new == -old);
            }
        }
    }
}
