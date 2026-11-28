//! `matrix_part` against its Lean model (`Spec.Compression.Verifier.matrixPass`).

use std::ops::{ControlFlow, Range};

use neo_ajtai::Commitment;
use neo_ccs::{GeometricRowRun, Mat};
use neo_math::{KExtensions, D, F, K};
use neo_reductions::superneo_eval::{
    FactoredEntries, FactoredRows, FactoredSlots, MatrixRowSink, MatrixRows, MatrixShape,
};
use neo_reductions::PiCcsError;
use nightstream_fprime::{load_bounded_depth_packages, ExpandedPackage, BOUNDED_DEPTH_PACKAGES_IDENTITY, PUBLIC_WORDS};
use p3_field::PrimeCharacteristicRing;
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

use super::{matrix_part, Challenges, Matrices, Uses, COLUMNS_PER_TASK, KAPPA};
use crate::support::{self, claim_of, conjugate, equality, random_extension, random_witness, Rows, MATRICES};
use crate::{key_blocks, layout, CeClaim, Norm, Statement};

struct Direct<'a> {
    rows: &'a [K],
    omega: &'a [K],
    blocks: &'a [K],
    form: &'a [K; D],
    sum: K,
}

impl MatrixRowSink for Direct<'_> {
    fn push_run(&mut self, row: usize, matrix: usize, run: GeometricRowRun<F>) -> Result<(), PiCcsError> {
        let weight = self.rows[row] * self.omega[matrix];
        let mut term = *run.initial();
        for column in run.column_start()..run.column_start() + run.len() {
            self.sum += weight * (self.blocks[column / D] * self.form[column % D]).scale_base(term);
            term *= *run.ratio();
        }
        Ok(())
    }

    fn finish_matrix_row(&mut self, _: usize, _: usize) -> Result<ControlFlow<()>, PiCcsError> {
        Ok(ControlFlow::Continue(()))
    }
}

fn direct(statements: &[Statement<'_>], challenges: &Challenges, uses: &Uses) -> K {
    let form = conjugate(&uses.form);
    statements
        .iter()
        .zip(&uses.claims)
        .map(|(statement, claim)| {
            let rows = statement
                .rows
                .physical
                .0
                .factored()
                .expect("rows")
                .expect("factored rows");
            let shape = rows.shape();
            let row_weights: Vec<K> = (0..shape.rows)
                .into_par_iter()
                .map(|row| equality(&statement.claim.r, row))
                .collect();
            let blocks: Vec<K> = (0..claim.blocks)
                .into_par_iter()
                .map(|block| equality(&claim.point, block))
                .collect();
            let omega: Vec<K> = (0..shape.matrices)
                .map(|matrix| challenges.omega.exp_u64((KAPPA + 1 + matrix) as u64))
                .collect();
            let part = |chunk: Range<usize>| {
                let mut sink = Direct {
                    rows: &row_weights,
                    omega: &omega,
                    blocks: &blocks,
                    form: &form,
                    sum: K::ZERO,
                };
                rows.visit_rows(chunk, &mut sink).expect("runs");
                sink.sum
            };
            let chunk = 1 << 10;
            let sum: K = (0..shape.rows.div_ceil(chunk))
                .into_par_iter()
                .map(|index| part(index * chunk..((index + 1) * chunk).min(shape.rows)))
                .sum();
            claim.coefficient * sum
        })
        .sum()
}

fn random_challenges(rng: &mut ChaCha8Rng, tables: usize, table_witness_vars: usize) -> Challenges {
    let mut extensions = |count: usize| -> Vec<K> { (0..count).map(|_| random_extension(rng)).collect() };
    let [omega, delta, gamma, mu] = extensions(4).try_into().expect("four challenges");
    Challenges {
        taus: std::array::from_fn(|index| F::from_u64(index as u64 + 7)),
        omega,
        delta,
        gamma,
        mu,
        psi: extensions(4).try_into().expect("one per lookup"),
        xi: extensions(tables),
        lambda: extensions(tables),
        beta: extensions(table_witness_vars),
    }
}

fn assert_matches_direct(rng: &mut ChaCha8Rng, statements: &[Statement<'_>]) {
    let blocks = statements
        .iter()
        .map(Statement::blocks)
        .max()
        .expect("a claim");
    let layout = layout(statements, key_blocks(blocks).expect("key blocks")).expect("layout");
    let challenges = random_challenges(rng, layout.tables().count(), layout.table_witness_vars);
    let rho: Vec<K> = (0..layout.witness_vars)
        .map(|_| random_extension(rng))
        .collect();
    let uses = Uses::new(&layout, &challenges, &rho);
    assert_eq!(
        matrix_part(statements, &challenges, &uses).expect("matrix part"),
        direct(statements, &challenges, &uses)
    );
}

#[test]
fn the_matrix_part_is_its_definition_on_random_rows() {
    let instances = support::instances();
    let mut rng = ChaCha8Rng::seed_from_u64(0x7765_6967);
    let point: Vec<K> = (0..support::POINT_VARS)
        .map(|_| random_extension(&mut rng))
        .collect();
    let shared = claim_of(&instances[0].rows, &instances[0].witness, &point);
    let wide = Rows::random_with_widest(&mut rng, 150, 70, 200);
    let wide_claim = claim_of(&wide, &random_witness(&mut rng, 70, 1), &point);
    let mut statements = support::statements(&instances);
    statements.extend([
        Statement {
            claim: &shared,
            rows: crate::StatementRows::single(&instances[0].rows),
            norm: Norm::BoundByCaller,
        },
        Statement {
            claim: &wide_claim,
            rows: crate::StatementRows::single(&wide),
            norm: Norm::BoundByCaller,
        },
    ]);
    assert_matches_direct(&mut rng, &statements);
}

#[test]
fn the_column_weights_are_their_definition_across_tasks() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x636f_6c73);
    let columns = 3 * COLUMNS_PER_TASK + 77;
    let (starts, widths): (Vec<u32>, Vec<u8>) = (0..20_000)
        .map(|_| {
            let width = rng.next_u32() as u8;
            (rng.next_u32() % (columns - usize::from(width) + 1) as u32, width)
        })
        .unzip();
    let weights: Vec<K> = starts.iter().map(|_| random_extension(&mut rng)).collect();
    let ratio = F::from_u64(7);
    let mut expected = vec![K::ZERO; columns];
    for ((&start, &width), &weight) in starts.iter().zip(&widths).zip(&weights) {
        let mut term = weight;
        for column in &mut expected[start as usize..][..usize::from(width)] {
            *column += term;
            term = term.scale_base(ratio);
        }
    }
    let slots = FactoredSlots {
        starts: &starts,
        widths: &widths,
        ratio,
    };
    let matrices = Matrices::of_slots(slots, weights, columns);
    let mut actual = vec![K::ZERO; columns];
    for (task, output) in actual.chunks_mut(COLUMNS_PER_TASK).enumerate() {
        matrices.add_columns(task, output);
    }
    assert!(actual == expected);
}

struct Circuit {
    expanded: ExpandedPackage,
    blocks: usize,
}

impl Circuit {
    fn new(expanded: ExpandedPackage) -> Self {
        let layout = expanded.layout();
        Self {
            blocks: layout.width().div_ceil(D),
            expanded,
        }
    }

    fn rows(&self) -> FactoredRows<'_> {
        let rows = self.expanded.rows();
        let spans = self.expanded.layout().spans();
        FactoredRows::new(
            self.shape(),
            rows.entries(),
            FactoredSlots {
                starts: &spans.starts,
                widths: &spans.widths,
                ratio: spans.ratio,
            },
        )
        .expect("factored rows")
    }
}

impl MatrixRows for Circuit {
    fn shape(&self) -> MatrixShape {
        MatrixShape {
            rows: self.expanded.rows().row_count(),
            columns: self.blocks * D,
            matrices: MATRICES,
        }
    }

    fn visit_rows(&self, rows: Range<usize>, sink: &mut dyn MatrixRowSink) -> Result<(), PiCcsError> {
        self.rows().visit_rows(rows, sink)
    }

    fn factored(&self) -> Result<Option<FactoredRows<'_>>, PiCcsError> {
        Ok(Some(self.rows()))
    }
}

fn random_claim(rng: &mut ChaCha8Rng) -> CeClaim {
    let mut field = |count: usize| -> Vec<F> { (0..count).map(|_| F::new(rng.next_u64())).collect() };
    let commitment = Commitment::new(KAPPA, field(KAPPA * D)).expect("commitment");
    let public = Mat::from_row_major(D, PUBLIC_WORDS / D, field(PUBLIC_WORDS));
    let mut extensions = |count: usize| -> Vec<K> { (0..count).map(|_| random_extension(rng)).collect() };
    CeClaim {
        c: commitment,
        X: public,
        r: extensions(28),
        eval_k: extensions(D),
        eval_a: (0..MATRICES).map(|_| extensions(D)).collect(),
        m_in: PUBLIC_WORDS,
        fold_digest: [0; 32],
        adv: None,
    }
}

#[test]
fn starting_claim_matches_the_weighted_public_equations() {
    let mut rng = ChaCha8Rng::seed_from_u64(19);
    let claims = [random_claim(&mut rng), random_claim(&mut rng)];
    let rows = Rows::random(&mut rng, 1, 1);
    let statements = claims.each_ref().map(|claim| Statement {
        claim,
        rows: crate::StatementRows::single(&rows),
        norm: Norm::Table { bound: 1 },
    });
    let ch = random_challenges(&mut rng, claims.len(), 0);
    let mut expected = ch.psi.iter().copied().sum::<K>() * ch.xi.iter().copied().sum::<K>();
    for (c, claim) in claims.iter().enumerate() {
        let mut target = K::ZERO;
        for e in 0..KAPPA + 1 + claim.eval_a.len() {
            let mut value = K::ZERO;
            for lane in 0..D {
                let coefficient = if e < KAPPA {
                    K::from(claim.c.data()[e * D + lane])
                } else if e == KAPPA {
                    claim.eval_k[lane]
                } else {
                    claim.eval_a[e - KAPPA - 1][lane]
                };
                value += coefficient * ch.delta.exp_u64(lane as u64);
            }
            target += ch.omega.exp_u64(e as u64) * value;
        }
        let public: K = (0..claim.m_in)
            .map(|i| ch.gamma.exp_u64(i as u64) * claim.X[(i % D, i / D)])
            .sum();
        target += ch.omega.exp_u64((KAPPA + 1 + claim.eval_a.len()) as u64) * public;
        expected += ch.mu.exp_u64(c as u64) * target;
    }
    assert_eq!(crate::claimed_sum(&statements, &ch), expected);
}

#[test]
fn the_matrix_part_is_its_definition_on_the_step_circuits() {
    let artifact = |name: &str| {
        std::fs::read(format!(
            "{}/../../formal/nightstream-fprime/artifacts/nightstream-fprime-bounded-depth-{name}-v1.json",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap_or_else(|error| panic!("read the {name} package: {error}"))
    };
    let packages = load_bounded_depth_packages(
        &artifact("light"),
        &artifact("refresh"),
        BOUNDED_DEPTH_PACKAGES_IDENTITY,
    )
    .expect("packages")
    .expand()
    .expect("expanded packages");
    let circuits = [Circuit::new(packages.light), Circuit::new(packages.refresh)];
    let mut rng = ChaCha8Rng::seed_from_u64(0x7374_6570);
    let claims: [CeClaim; 3] = std::array::from_fn(|_| random_claim(&mut rng));
    let table = Norm::Table { bound: 10_368 };
    for (index, fresh) in circuits.iter().enumerate() {
        let statements = [
            Statement {
                claim: &claims[0],
                rows: crate::StatementRows {
                    physical: crate::PhysicalRows(&circuits[0]),
                    factored: Some(circuits[0].rows()),
                    index: 0,
                },
                norm: table,
            },
            Statement {
                claim: &claims[1],
                rows: crate::StatementRows {
                    physical: crate::PhysicalRows(&circuits[1]),
                    factored: Some(circuits[1].rows()),
                    index: 1,
                },
                norm: table,
            },
            Statement {
                claim: &claims[2],
                rows: crate::StatementRows {
                    physical: crate::PhysicalRows(fresh),
                    factored: Some(fresh.rows()),
                    index,
                },
                norm: Norm::BoundByCaller,
            },
        ];
        assert_matches_direct(&mut rng, &statements);
    }
}

struct LeanRows {
    shape: MatrixShape,
    offsets: Vec<usize>,
    slots: Vec<u32>,
    coefficients: Vec<F>,
    starts: Vec<u32>,
    widths: Vec<u8>,
    ratio: F,
}

impl LeanRows {
    fn new(relation: &serde_json::Value) -> Self {
        let number = |value: &serde_json::Value| value.as_u64().expect("a natural number");
        let numbers = |value: &serde_json::Value| -> Vec<u64> {
            let numbers = value.as_array().expect("numbers").iter();
            numbers.map(number).collect()
        };
        let (mut offsets, mut slots, mut coefficients) = (vec![0], Vec::new(), Vec::new());
        let rows = relation[5].as_array().expect("rows");
        for row in rows {
            let matrices = row.as_array().expect("matrices");
            assert_eq!(matrices.len(), MATRICES);
            for matrix in matrices {
                for entry in matrix.as_array().expect("entries") {
                    slots.push(number(&entry[0]) as u32);
                    coefficients.push(F::from_u64(number(&entry[1])));
                }
                offsets.push(slots.len());
            }
        }
        assert_eq!(rows.len() as u64, number(&relation[0]));
        Self {
            shape: MatrixShape {
                rows: rows.len(),
                columns: number(&relation[1]) as usize,
                matrices: MATRICES,
            },
            offsets,
            slots,
            coefficients,
            starts: numbers(&relation[3])
                .into_iter()
                .map(|start| start as u32)
                .collect(),
            widths: numbers(&relation[4])
                .into_iter()
                .map(|width| width as u8)
                .collect(),
            ratio: F::from_u64(number(&relation[2])),
        }
    }

    fn rows(&self) -> FactoredRows<'_> {
        FactoredRows::new(
            self.shape,
            FactoredEntries {
                ports: neo_ccs::sparse::FactoredPorts::Offsets(&self.offsets),
                slots: &self.slots,
                coefficients: &self.coefficients,
            },
            FactoredSlots {
                starts: &self.starts,
                widths: &self.widths,
                ratio: self.ratio,
            },
        )
        .expect("factored rows")
    }
}

impl MatrixRows for LeanRows {
    fn shape(&self) -> MatrixShape {
        self.shape
    }

    fn visit_rows(&self, rows: Range<usize>, sink: &mut dyn MatrixRowSink) -> Result<(), PiCcsError> {
        self.rows().visit_rows(rows, sink)
    }

    fn factored(&self) -> Result<Option<FactoredRows<'_>>, PiCcsError> {
        Ok(Some(self.rows()))
    }
}

#[test]
fn the_matrix_part_is_the_lean_matrix_pass() {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../formal/nightstream-fprime/artifacts/nightstream-fprime-matrix-pass-parity-v1.json");
    let file: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("Lean matrix pass file")).expect("JSON");
    assert_eq!(file[0].as_u64(), Some(1), "Lean matrix pass schema");
    let scalars = |value: &serde_json::Value| -> Vec<K> {
        let scalars = value.as_array().expect("values of K").iter();
        let word = |word: &serde_json::Value| F::from_u64(word.as_u64().expect("u64"));
        scalars
            .map(|pair| neo_math::from_complex(word(&pair[0]), word(&pair[1])))
            .collect()
    };
    let cases = file[1].as_array().expect("cases");
    assert_eq!(cases.len(), 3);
    for case in cases {
        let relations: Vec<LeanRows> = case[0]
            .as_array()
            .expect("relations")
            .iter()
            .map(LeanRows::new)
            .collect();
        assert!(relations.iter().any(|rows| {
            let wide =
                |(&start, &width): (&u32, &u8)| start as usize / D + 2 <= (start as usize + width as usize - 1) / D;
            rows.starts.iter().zip(&rows.widths).any(wide)
        }));
        let claims: Vec<(usize, CeClaim, Norm)> = case[1]
            .as_array()
            .expect("claims")
            .iter()
            .map(|claim| {
                let norm = match claim[2].as_u64().expect("the norm word") {
                    0 => Norm::BoundByCaller,
                    word => Norm::Table { bound: word - 1 },
                };
                let relation = claim[0].as_u64().expect("relation") as usize;
                let claim = CeClaim {
                    c: Commitment::zeros(KAPPA),
                    X: Mat::from_row_major(D, 0, Vec::new()),
                    r: scalars(&claim[1]),
                    eval_k: Vec::new(),
                    eval_a: vec![Vec::new(); MATRICES],
                    m_in: 0,
                    fold_digest: [0; 32],
                    adv: None,
                };
                (relation, claim, norm)
            })
            .collect();
        let statements: Vec<Statement<'_>> = claims
            .iter()
            .map(|(relation, claim, norm)| Statement {
                claim,
                rows: crate::StatementRows {
                    physical: crate::PhysicalRows(&relations[*relation]),
                    factored: Some(relations[*relation].rows()),
                    index: *relation,
                },
                norm: *norm,
            })
            .collect();
        let sizes: Vec<(usize, Norm)> = statements
            .iter()
            .map(|statement| (statement.blocks(), statement.norm))
            .collect();
        let layout = crate::Layout::new(&sizes, 512).expect("layout");
        let [mu, omega, delta] = scalars(&case[2]).try_into().expect("three challenges");
        let challenges = Challenges {
            taus: [F::ZERO; 4],
            omega,
            delta,
            gamma: K::ZERO,
            mu,
            psi: [K::ZERO; 4],
            xi: Vec::new(),
            lambda: Vec::new(),
            beta: Vec::new(),
        };
        let rho = scalars(&case[3]);
        assert_eq!(rho.len(), layout.witness_vars);
        let uses = Uses::new(&layout, &challenges, &rho);
        let expected = scalars(&serde_json::Value::Array(vec![case[4].clone()]))[0];
        assert_eq!(
            matrix_part(&statements, &challenges, &uses).expect("matrix part"),
            expected
        );
        assert_eq!(direct(&statements, &challenges, &uses), expected);
    }
}

#[test]
fn terminal_public_and_padding_weights_match_the_boolean_cube() {
    let mut rng = ChaCha8Rng::seed_from_u64(24);
    let rho: Vec<K> = (0..10).map(|_| random_extension(&mut rng)).collect();
    let claim: Vec<K> = (0..12).map(|_| random_extension(&mut rng)).collect();
    for gamma in [K::ZERO, K::ONE, random_extension(&mut rng)] {
        for count in [0, 1, 2, 31, 320, 1023, 1024] {
            let expected: K = (0..count)
                .map(|i| equality(&rho, i) * gamma.exp_u64(i as u64))
                .sum();
            assert_eq!(super::public::weight(&rho, count, gamma), expected);
        }
    }
    let form = std::array::from_fn(|_| random_extension(&mut rng));
    let omega = random_extension(&mut rng);
    let low: [K; D] = std::array::from_fn(|h| equality(&claim[..6], h));
    let lanes = conjugate(&low);
    let dot = super::dot(&form, &lanes);
    for blocks in [1, 7, 16] {
        let prefix: K = (0..blocks)
            .map(|j| equality(&rho[6..], j) * equality(&claim[6..], j))
            .sum();
        let value = super::padding::value(
            &form,
            &rho[6..],
            blocks,
            &claim,
            crate::akita::requests::Word::from_coordinate(omega),
        );
        assert_eq!(value.coordinate(), omega.exp_u64(KAPPA as u64) * dot * prefix);
    }
}

#[test]
fn terminal_lookup_matches_the_prover_table_and_rejects_poles() {
    let mut rng = ChaCha8Rng::seed_from_u64(197);
    let rho: Vec<K> = (0..18).map(|_| random_extension(&mut rng)).collect();
    let mut ch = random_challenges(&mut rng, 1, 0);
    for bound in [0u64, 2, 1920, 10112, 32767] {
        let count = 2 * bound as usize + 1;
        let vars = count.next_power_of_two().trailing_zeros() as usize;
        let counts = crate::layout::CellSlice {
            offset: 3 << vars,
            vars,
        };
        ch.taus = std::array::from_fn(|k| F::new(bound + 1 + k as u64));
        let table = super::count_weights(bound, ch.lambda[0], &ch).expect("off-table challenges");
        let expected = counts.selector(&rho) * super::dot(&super::equality(&rho[..vars], count), &table);
        assert_eq!(
            super::closed_counts(counts, bound, ch.lambda[0], &ch, &rho).unwrap(),
            expected
        );
        for (k, pole) in [F::new(bound), -F::new(bound), F::ZERO, -F::new(bound / 2)]
            .into_iter()
            .enumerate()
        {
            let saved = ch.taus[k];
            ch.taus[k] = pole;
            assert!(matches!(
                super::closed_counts(counts, bound, ch.lambda[0], &ch, &rho),
                Err(crate::Error::Challenge)
            ));
            ch.taus[k] = saved;
        }
    }
}
