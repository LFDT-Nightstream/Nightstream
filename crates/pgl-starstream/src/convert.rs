//! # A run's application rows on the joint memory block (DR-030, sections 1, 4 and 5; DR-038;
//! `Implementation/Circuits/Rows/Rows.lean`)
//!
//! `joint` turns the `Application rows` of one step of a [`Run`] into rows
//! `a·b + s^7 = c` (DR-032, SuperNeo's gate `a·b − c + s^7 = 0`) through the step builder's
//! assertions, so the cells come out in the shapes the assembly checks: row order, increasing
//! columns within a row, no zero value. The rows are classified from the R1CS alone.
//!
//! | R1CS row | our rows | Lean |
//! |---|---|---|
//! | `q·(x² − x) = 0` in `x` alone, a bit | `x·x = x`, once a bit (a repeat is dropped) | `Row.bit` |
//! | one side constant | the linear row `C − k·B = 0`, dropped when it is `0 = 0` | `Row.output` |
//! | an S-box chain `x2 = e·e`, `x4 = x2·x2`, `x6 = x4·x2`, `x7 = x6·e` | `e^7 = x7`, and `x2`, `x4`, `x6` go | `Row.pow7` |
//! | `a·b = c`, any other | `a·b = c`, the same row | `Row.product` |
//!
//! A chain is replaced only when no other row reads `x2`, `x4` or `x6` and they are the
//! application's private words, so its rows are equivalent to the one row.
//!
//! **Columns.** The rows read `app_in` as the block's opened state, `app_out` and the private words
//! as its private inputs, and an operation slot's flags, address and values as its memory port.
//! A slot's words are in the order `pad`, `is_write`, `is_ram`, the address, the read and the
//! written value, the read stamp and the difference bits, which the converter checks against the
//! geometry. A kept row that reads any other word of SuperNeo's memory step is refused. A variable
//! no kept row reads is dropped: the unreferenced private words and the S-box chains' `x2`, `x4`
//! and `x6`.
//!
//! **The layout**: a lane for a bit and for a private word whose column family the application
//! declares `Boolean` (a product of two bits, with no bit row); a field value's 41 lanes for any
//! other column (DR-033, item 4).

pub(crate) mod joint;

use std::collections::HashMap;

use protogalattice::{Affine, Fq, MemoryGeometry, Row, Span, StepBuilder};

use crate::export::{Form, R1csRow, Run};

/// Why a run's rows did not convert.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConvertError {
    /// Application row `row` is a nonzero constant, so no witness holds it.
    Unsatisfiable { row: usize },
    /// The run's operation slots are not the geometry's: their words or their fields' first words
    /// (`Words.opWords`, `encodeOp`).
    Slots,
    /// A kept row reads `variable`, a word of SuperNeo's memory step or of its state that the
    /// joint block does not hold.
    View { variable: u32 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Plan<'a> {
    Bit(u32),
    Linear(Form),
    Mul(&'a R1csRow),
    Pow7(&'a Form, u32),
}

impl Plan<'_> {
    fn constrain(&self, builder: &mut StepBuilder<Row>, var: impl Fn(u32) -> Affine, affine: impl Fn(&Form) -> Affine) {
        match self {
            Self::Bit(x) => builder.assert_mul(var(*x), var(*x), var(*x)),
            Self::Linear(f) => builder.assert_eq(affine(f), Fq::ZERO),
            Self::Mul(row) => builder.assert_mul(affine(&row.a), affine(&row.b), affine(&row.c)),
            Self::Pow7(e, y) => builder.assert_pow7(affine(e), var(*y)),
        }
    }

    fn mark_reads(&self, read: &mut [bool]) {
        let mut form = |f: &Form| {
            for &(column, _) in &f.terms {
                read[column as usize] = true;
            }
        };
        match self {
            Self::Bit(x) => read[*x as usize] = true,
            Self::Linear(f) => form(f),
            Self::Mul(row) => {
                for f in [&row.a, &row.b, &row.c] { form(f); }
            }
            Self::Pow7(e, y) => {
                form(e);
                read[*y as usize] = true;
            }
        }
    }
}

/// `x` alone in `q·(x² − x) = 0`: a bit row, whatever its coefficients.
fn bit_row(row: &R1csRow) -> Option<u32> {
    let (a, b, c) = (row.a.single()?, row.b.single()?, &row.c);
    let x = a.0;
    if b.0 != x || c.terms.iter().any(|&(v, _)| v != x) {
        return None;
    }
    let (ka, kb, kc) = (a.2, b.2, c.terms.first().map_or(Fq::ZERO, |t| t.1));
    let (a0, b0, c0) = (a.1, b.1, c.constant);
    let (q2, q1, q0) = (ka * kb, ka * b0 + kb * a0 - kc, a0 * b0 - c0);
    (q0 == Fq::ZERO && q2 != Fq::ZERO && q1 == -q2).then_some(x)
}

/// The S-box chains `x2 = e·e`, `x4 = x2·x2`, `x6 = x4·x2`, `x7 = x6·e` whose `x2`, `x4` and `x6`
/// are private words that no other row reads: for each, its four rows and `(e, x7)`.
fn sbox_chains<'a>(rows: &'a [R1csRow], refs: &[u32], private: impl Fn(u32) -> bool) -> Vec<([usize; 4], &'a Form, u32)> {
    // The row that defines each variable as a product: `C = z[y]` exactly.
    let mut def: HashMap<u32, Option<usize>> = HashMap::new();
    for (r, row) in rows.iter().enumerate() {
        if let Some(y) = row.c.as_var()
            && !row.a.is_constant()
            && !row.b.is_constant()
        {
            def.entry(y).and_modify(|d| *d = None).or_insert(Some(r));
        }
    }
    let defined = |v: u32| def.get(&v).copied().flatten();
    let pair = |r: usize| (rows[r].a.as_var(), rows[r].b.as_var());
    let mut used = vec![false; rows.len()];
    let mut chains = Vec::new();
    for (r7, row) in rows.iter().enumerate() {
        let Some(x7) = row.c.as_var() else { continue };
        for (x6_form, e) in [(&row.a, &row.b), (&row.b, &row.a)] {
            let Some(x6) = x6_form.as_var() else { continue };
            let Some(r6) = defined(x6) else { continue };
            let (u, v) = pair(r6);
            let (Some(u), Some(v)) = (u, v) else { continue };
            let Some((x4, x2)) = [(u, v), (v, u)].into_iter().find(|&(x4, x2)| defined(x4).is_some_and(|r4| pair(r4) == (Some(x2), Some(x2)))) else { continue };
            let (Some(r4), Some(r2)) = (defined(x4), defined(x2)) else { continue };
            let (a2, b2) = (&rows[r2].a, &rows[r2].b);
            let distinct = r2 != r4 && r4 != r6 && r6 != r7 && r2 != r6 && r2 != r7 && r4 != r7;
            let unread = refs[x2 as usize] == 4 && refs[x4 as usize] == 2 && refs[x6 as usize] == 2;
            if a2 == e && b2 == e && distinct && unread && [x2, x4, x6].into_iter().all(&private) && [r2, r4, r6, r7].iter().all(|&r| !used[r]) {
                for r in [r2, r4, r6, r7] {
                    used[r] = true;
                }
                chains.push(([r2, r4, r6, r7], e, x7));
                break;
            }
        }
    }
    chains
}

struct Planned<'a> {
    plans: Vec<Plan<'a>>,
    bit: Vec<bool>,
    read: Vec<bool>,
}

fn plan(run: &Run) -> Result<Planned<'_>, ConvertError> {
    let rows = &run.rows;
    let mut refs = vec![0u32; run.variables];
    for row in rows {
        for f in [&row.a, &row.b, &row.c] {
            for &(v, _) in &f.terms {
                refs[v as usize] += 1;
            }
        }
    }
    let bits: Vec<Option<u32>> = rows.iter().map(bit_row).collect();
    let mut bit = vec![false; run.variables];
    let chains = sbox_chains(rows, &refs, |v| run.app_aux.contains(&v));
    let mut chain_of: HashMap<usize, Option<(&Form, u32)>> = HashMap::new();
    for ([r2, r4, r6, r7], e, x7) in chains {
        chain_of.extend([(r2, None), (r4, None), (r6, None)]);
        chain_of.insert(r7, Some((e, x7)));
    }
    for x in bits.iter().flatten() {
        bit[*x as usize] = true;
    }
    let mut seen = vec![false; run.variables];
    let mut plans = Vec::with_capacity(rows.len());
    for (r, row) in rows.iter().enumerate() {
        let (a, b, c) = (&row.a, &row.b, &row.c);
        if let Some(chain) = chain_of.get(&r) {
            if let Some((e, x7)) = chain {
                plans.push(Plan::Pow7(e, *x7));
            }
            continue;
        }
        if let Some(x) = bits[r] {
            if !std::mem::replace(&mut seen[x as usize], true) {
                plans.push(Plan::Bit(x));
            }
            continue;
        }
        if a.is_constant() || b.is_constant() {
            let linear = if a.is_constant() { c.add_scaled(-a.constant, b) } else { c.add_scaled(-b.constant, a) };
            if linear.is_constant() {
                if linear.constant != Fq::ZERO {
                    return Err(ConvertError::Unsatisfiable { row: r });
                }
            } else {
                plans.push(Plan::Linear(linear));
            }
            continue;
        }
        plans.push(Plan::Mul(row));
    }
    let mut read = vec![false; run.variables];
    for p in &plans {
        p.mark_reads(&mut read);
    }
    Ok(Planned { plans, bit, read })
}

/// Private word `v`'s span: a lane for a bit and a word declared `Boolean`, a field value for any
/// other.
fn span(run: &Run, bit: &[bool], v: u32) -> Span {
    if bit[v as usize] || run.declared_boolean[v as usize] { Span::Lane } else { Span::Field }
}

/// The first word of each field of an operation slot in a step's words (`encodeOp`,
/// `OpSlotBits.word`): `pad`, `is_write`, `is_ram`, the address, the read value, the written value,
/// the read stamp and the difference bits.
fn op_fields(g: &MemoryGeometry) -> [usize; 8] {
    let a = 3 + g.addr_width();
    [0, 1, 2, 3, a, a + 32, a + 64, g.op_width()]
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use protogalattice::{ExecuteError, Fq, MemoryGeometry, Span};

    use super::{ConvertError, Plan, bit_row, op_fields, plan};
    use crate::{Form, R1csRow, Run};

    fn k(v: i64) -> Fq {
        Fq::from_i64(v)
    }

    /// `Σ c·z[v] + constant`.
    fn form(terms: &[(u32, i64)], constant: i64) -> Form {
        Form::new(terms.iter().map(|&(v, c)| (v, k(c))).collect(), k(constant))
    }

    fn row(a: Form, b: Form, c: Form) -> R1csRow {
        R1csRow { a, b, c }
    }

    /// A geometry of one operation slot of 70 words: a 1-bit address and timestamps.
    const GEOMETRY: MemoryGeometry = MemoryGeometry { r: 1, mu: 1, w_ts: 1, b_ops: 1, b_scan: 1, n: 4, s_max: 1 };

    /// Variables: the state in at 0 to 3, then private word `k` at `4 + k`: `app_in` at 4 and 5,
    /// `app_out` at 6 and 7, `app_aux` from 8 to 29, `op_slots` from 30 to 99, then the state out
    /// from 100. Word 24 is declared `Boolean`, and words 25 to 29 are read by no row. With
    /// `read_x4`, one more row reads the S-box chain's `x4`.
    fn rows(read_x4: bool) -> Vec<R1csRow> {
        let v = Form::var;
        let e = form(&[(15, 1)], 3);
        let mut rows = vec![
            row(v(8), form(&[(8, 1)], -1), Form::default()),                    // a bit
            row(form(&[(8, -1)], 1), v(8), Form::default()),                    // the same bit again
            row(form(&[(9, 2)], 0), v(9), form(&[(9, 2)], 0)),                  // a bit, scaled
            row(Form::constant(k(1)), form(&[(4, 1), (8, 1)], 0), v(6)),        // app_out0 = app_in0 + b
            row(v(8), v(10), Form::default()),                                  // a zero product
            row(v(11), form(&[(9, -1)], 1), v(12)),                             // a bit factor 1 − x
            row(form(&[(13, 1)], 2), form(&[(13, 1)], 2), v(14)),               // a square
            row(e.clone(), e.clone(), v(16)),                                   // the S-box chain
            row(v(16), v(16), v(17)),
            row(v(17), v(16), v(18)),
            row(v(18), e, v(19)),
            row(form(&[(20, 1), (13, 1)], 0), form(&[(21, 1)], -1), form(&[(22, 1), (23, 1)], 0)), // general
            row(v(24), Form::constant(k(1)), v(30)),                            // the declared Boolean is slot 0's pad
            row(v(5), v(9), v(7)),                                              // app_out1 = app_in1 · b
            row(Form::constant(k(0)), Form::constant(k(5)), Form::default()),   // 0 = 0
        ];
        if read_x4 {
            rows.push(row(Form::constant(k(1)), v(17), v(17)));
        }
        rows
    }

    const VARIABLES: usize = 104;

    /// One step's witness, `app_in = (i0, i1)`.
    fn witness(i0: u64, i1: u64) -> Vec<Fq> {
        let mut z = vec![Fq::ZERO; VARIABLES];
        let e = 5u64;
        let words = [
            (4, i0), (5, i1), (6, i0 + 1), (7, 0), (8, 1), (9, 0), (10, 0), (11, 7), (12, 7), (13, 5), (14, 49), (15, 2),
            (16, e * e), (17, e.pow(4)), (18, e.pow(6)), (19, e.pow(7)), (20, 4), (21, 3), (22, 10), (23, 8), (24, 1), (30, 1),
        ];
        for (v, w) in words {
            z[v] = Fq::reduce(w);
        }
        z
    }

    fn run(read_x4: bool) -> Run {
        let mut declared_boolean = vec![false; VARIABLES];
        declared_boolean[24] = true;
        Run {
            name: "test".into(),
            circuit_rows: 15,
            variables: VARIABLES,
            rows: rows(read_x4),
            app_in: 4..6,
            app_out: 6..8,
            app_aux: 8..30,
            op_slots: 30..100,
            state: vec!["s0".into(), "s1".into()],
            declared_boolean,
            geometry: GEOMETRY,
            op_words: GEOMETRY.op_words(),
            op_fields: op_fields(&GEOMETRY),
            rom: vec![1, 3],
        }
    }

    #[test]
    #[ignore = "builds a v1 live prover from the lane package"]
    fn live_batch_rejects_a_ninth_running_claim_before_reading_witnesses() {
        use crate::live::{
            LiveError, RunStart, Transaction, TransactionProver, application::Execution,
        };
        use pgl_application::nebula::live::Step;
        use protogalattice::compress::CompressError;

        let package =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/lane_package");
        let template = run(false);
        let no_witness = || Execution {
            start: RunStart {
                geometry: GEOMETRY,
                rom: template.rom.clone(),
                ram: vec![0; 2],
                initial: vec![Fq::ZERO; 2],
            },
            steps: vec![
                Step {
                    values: vec![],
                    ops: vec![],
                };
                GEOMETRY.n
            ],
        };
        let interleaving = no_witness();
        let wasm: Vec<_> = (0..8).map(|i| (i, no_witness())).collect();
        let prover = TransactionProver::load(&package, &[&template], &template).unwrap();
        assert!(matches!(
            prover
                .start()
                .push(&Transaction::new(&wasm[..7], &interleaving)),
            Err(LiveError::Input(_))
        ));
        let excess = prover.start().push(&Transaction::new(&wasm, &interleaving));
        assert!(
            matches!(
                excess,
                Err(LiveError::Compression(CompressError::Layout(_)))
            ),
            "{:?}",
            excess.err()
        );
    }

    #[test]
    fn trusted_auxiliary_and_operation_columns_cannot_overlap() {
        use super::joint::JointBlock;
        use crate::live::LiveError;

        let mut moved_aux = run(false);
        moved_aux.app_aux.end += 1;
        let mut moved_ops = run(false);
        moved_ops.op_slots = 29..99;
        for template in [moved_aux, moved_ops] {
            assert!(matches!(
                JointBlock::new(&template),
                Err(LiveError::Input("invalid trusted application layout"))
            ));
        }
    }

    fn execute_first_step(
        block: &super::joint::JointBlock,
        source: &[Fq],
        operation: protogalattice::MemoryOperation,
    ) -> Result<(), ExecuteError> {
        use protogalattice::Secret;
        let ram = [1, 3];
        let state = &source[4..6];
        let inputs: Vec<_> = block.inputs.iter().map(|&v| source[v as usize]).collect();
        let shape = block.circuit.shape();
        let mut witness = shape
            .public_witness(&ram, state, &inputs, &[operation])
            .unwrap();
        let initial = shape.committed_root(&ram, state).unwrap();
        let zero = [Fq::ZERO; 4];
        witness.private_inputs.extend(zero.map(Secret::new));
        witness.private_inputs.extend(initial.map(Secret::new));
        witness.private_inputs.extend([Fq::ZERO; 6].map(Secret::new));
        block
            .circuit
            .step()
            .execute(&zero, &witness.private_inputs)
            .map(|_| ())
    }

    #[test]
    fn joint_rows_read_the_actual_operation_and_open_the_application_state() {
        use super::joint::JointBlock;
        use protogalattice::MemoryOperation::{Pad, Read, Store};

        let mut template = run(false);
        for i in [3, 4, 36] {
            template.rows.push(row(
                Form::var(30 + i),
                Form::constant(Fq::ONE),
                Form::constant(Fq::ONE),
            ));
        }
        let block = JointBlock::new(&template).unwrap();
        let run_step = |operation, output| {
            let mut source = witness(3, 4);
            source[24] = Fq::ZERO;
            source[6] = output;
            execute_first_step(&block, &source, operation)
        };
        assert_eq!(run_step(Read { address: 1 }, k(4)), Ok(()));
        for bad in [
            Pad,
            Read { address: 0 },
            Store {
                address: 3,
                value: 2,
            },
        ] {
            assert_eq!(run_step(bad, k(4)), Err(ExecuteError::Unsatisfied));
        }
        assert_eq!(
            run_step(Read { address: 1 }, k(5)),
            Err(ExecuteError::Unsatisfied)
        );
    }

    #[test]
    fn joint_rows_reject_a_rom_of_the_wrong_size() {
        use super::joint::JointBlock;
        use crate::live::LiveError;
        use protogalattice::JointMemoryError;

        let mut template = run(false);
        template.rom.truncate(1);
        assert!(matches!(
            JointBlock::new(&template),
            Err(LiveError::Joint(JointMemoryError::InputLength {
                input: "ROM",
                expected: 2,
                found: 1
            }))
        ));
    }

    #[test]
    fn joint_rows_cannot_read_global_stamps_or_private_memory_columns() {
        use super::joint::JointBlock;
        use crate::live::LiveError;

        for variable in [3, 98, 99, 100] {
            let mut template = run(false);
            template.rows.push(row(
                Form::var(variable),
                Form::constant(Fq::ONE),
                Form::default(),
            ));
            assert!(matches!(JointBlock::new(&template),
                Err(LiveError::Convert(ConvertError::View { variable: v })) if v == variable));
        }
    }

    #[test]
    fn a_bit_row_is_one_in_x_alone() {
        let x = Form::var(3);
        assert_eq!(bit_row(&row(x.clone(), form(&[(3, 1)], -1), Form::default())), Some(3));
        assert_eq!(bit_row(&row(x.clone(), x.clone(), x.clone())), Some(3), "x·x = x");
        assert_eq!(bit_row(&row(x.clone(), x.clone(), form(&[(3, 1)], 1))), None, "x·x = x + 1");
        assert_eq!(bit_row(&row(x, Form::var(4), Form::default())), None, "two variables");
    }

    fn kinds(plans: &[Plan<'_>]) -> [usize; 4] {
        let mut counts = [0; 4];
        for plan in plans {
            counts[match plan {
                Plan::Bit(_) => 0,
                Plan::Linear(_) => 1,
                Plan::Mul(_) => 2,
                Plan::Pow7(..) => 3,
            }] += 1;
        }
        counts
    }

    #[test]
    fn every_row_kind_converts() {
        use super::joint::JointBlock;
        use protogalattice::MemoryOperation::Read;

        let s = run(false);
        assert_eq!(kinds(&plan(&s).unwrap().plans), [2, 2, 5, 1]);
        let block = JointBlock::new(&s).unwrap();
        assert_eq!(
            block.inputs,
            [8, 9, 24, 10, 11, 12, 13, 14, 15, 19, 20, 21, 22, 23, 6, 7]
        );
        let first = block.circuit.shape().bit_inputs() + s.state.len();
        assert_eq!(
            block.circuit.spans()[first..][..block.inputs.len()],
            [vec![Span::Lane; 3], vec![Span::Field; 13]].concat()
        );
        let mut z = witness(3, 4);
        z[24] = Fq::ZERO;
        let execute = |z: &[Fq]| execute_first_step(&block, z, Read { address: 1 });
        assert_eq!(execute(&z), Ok(()));
        z[12] += Fq::ONE;
        assert_eq!(
            execute(&z),
            Err(ExecuteError::Unsatisfied),
            "a product changed"
        );
    }

    #[test]
    fn slots_that_are_not_the_geometrys_are_refused() {
        use super::joint::JointBlock;
        use crate::live::LiveError;

        let refused = |s: &Run| {
            matches!(
                JointBlock::new(s),
                Err(LiveError::Convert(ConvertError::Slots))
            )
        };
        let mut s = run(false);
        s.op_words += 1;
        assert!(refused(&s), "another slot width");
        let mut s = run(false);
        s.op_fields.swap(1, 2);
        assert!(refused(&s), "another field order");
    }

    /// An S-box chain whose `x4` another row reads stays four rows, four products, and a row that
    /// is a nonzero constant is refused.
    #[test]
    fn a_chain_read_elsewhere_stays() {
        assert_eq!(kinds(&plan(&run(true)).unwrap().plans), [2, 2, 9, 0]);
        let mut s = run(false);
        s.rows.push(row(Form::constant(k(1)), Form::constant(k(1)), Form::default()));
        assert_eq!(plan(&s).err(), Some(ConvertError::Unsatisfiable { row: 15 }));
    }
}
