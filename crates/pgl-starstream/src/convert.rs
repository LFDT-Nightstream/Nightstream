//! # A run's application rows as cells on DR-037's whole-run step block (DR-029, "The circuits can
//! attach to our IVC"; DR-030, sections 1, 4 and 5, unit H7b2; DR-037;
//! `Implementation/Circuits/Rows/Rows.lean`, `Implementation/Nebula/Circuit/WholeRun/Joined.lean`)
//!
//! [`Block::new`] turns the `Application rows` of one step of a [`Run`] into rows
//! `a·b + s^7 = c` (DR-032, SuperNeo's gate `a·b − c + s^7 = 0`) through the step builder's
//! assertions, so the cells come out in the shapes the assembly checks: row order, increasing
//! columns within a row, no zero value. The rows are classified from the R1CS alone.
//! [`Block::join`] joins a copy of them a step to Lean's step block of `n` steps, `N` for the
//! interleaving and one for every WASM size (`JoinedBlock`, Lean's `RunBlock.joined`), whose rows
//! bind what each copy reads of the memory and the state words.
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
//! **Columns.** The block is a circuit of state width 0: column 0 is the constant, then its private
//! inputs, a step's words in the whole-run order (`RunWords`) and then the application's private
//! words that the kept rows read, the lanes first. The rows read the step block's view where the
//! step block holds it (DR-030 H7b2's plan, section 1):
//!
//! | export variable | the step's word |
//! |---|---|
//! | operation slot `j`'s word `k`, `op_slots.start + j·op_words + k` | `RunWords.op p j k`, `63 + j·op_words + k` |
//! | `app_in` word `i` | `RunWords.memoryCount + i` |
//! | `app_out` word `i` | `RunWords.memoryCount + width + i` |
//!
//! A slot's words map one to one, since both orders are `pad`, `is_write`, `is_ram`, the address,
//! the read and the written value, the read stamp and the difference bits, which the converter
//! checks against the geometry. So the step block's rows bind the slot words the application
//! reads to the memory, and its state checks bind `app_in` and `app_out` into `z_i` and `z_{i+1}`
//! with the run's carry. A kept row that reads any other word of SuperNeo's memory step is
//! refused. A variable no kept row reads is dropped: the unreferenced private words and the S-box
//! chains' `x2`, `x4` and `x6`. The interleaving's step block of 8 steps holds 8 copies of the same
//! rows, copy `k` on step `k`'s words, copy `k + 1`'s `app_in` on copy `k`'s `app_out` words
//! (DR-033's item 7). A WASM run's step block is one step, one copy, an IVC step a step.
//!
//! **The layout** ([`Block::spans`]), the own columns' spans after the step block's: a lane for a
//! bit and for a private word whose column family the application declares `Boolean` (a product
//! of two bits, with no bit row); a field value's 41 lanes for any other column (DR-033, item 4).

pub(crate) mod joint;

use std::collections::HashMap;
use std::ops::Range;

use protogalattice::{Affine, AppShape, AssemblyError, BuildError, Fq, JoinedBlock, LeanBlock, MemoryGeometry, Row, RunWords, Span, StepBuilder, StepCircuit, Word};

use crate::export::{Form, R1csRow, Run};

/// Why a run's rows did not convert or join.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConvertError {
    /// Application row `row` is a nonzero constant, so no witness holds it.
    Unsatisfiable { row: usize },
    /// The export's operation slots are not the step block's: their words or their fields'
    /// first words are not the geometry's (`Words.opWords`, `encodeOp`).
    Slots,
    /// A kept row reads `variable`, a word of SuperNeo's memory step or of its state that is
    /// not in the step block's view.
    View { variable: u32 },
    /// The step builder refused the block.
    Build(BuildError),
    /// The step block has `found` words, not the `expected` words of the block of its steps, the
    /// run's geometry and state width (`RunWords.chainCount` of the free application).
    Words { expected: usize, found: usize },
    /// `JoinedBlock::new` refused the join.
    Join(AssemblyError),
}

/// What the application's rows became, and the block's sizes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// The `Application rows`, R1CS.
    pub r1cs_rows: usize,
    /// The bit rows kept, and the repeats dropped.
    pub bit_rows: usize,
    pub repeated_bit_rows: usize,
    /// The linear rows kept, and those that read no variable, dropped.
    pub linear_rows: usize,
    pub trivial_rows: usize,
    /// The products `a·b = c` and the native S-boxes, one row each.
    pub products: usize,
    pub sboxes: usize,
    /// The variables the kept rows read, the application's private words none reads, and the
    /// S-box chains' `x2`, `x4` and `x6`.
    pub words_read: usize,
    pub unreferenced_private_words: usize,
    pub sbox_intermediates: usize,
    /// Of the variables read, a step's words: the operation slots' words and the state words.
    pub view_words: usize,
    /// The own columns on one lane: bits, and private words declared `Boolean` without a bit row.
    pub bits: usize,
    pub declared_booleans: usize,
    /// The block: its rows, its private inputs (a step's words, then the application's),
    /// and its own columns on one lane and on a field value's 41.
    pub rows: usize,
    pub private_inputs: usize,
    pub lane_columns: usize,
    pub field_columns: usize,
}

/// One of our rows, on the export's variables (the module's table).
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

/// The application's rows of one step of a run, as a circuit on a step's words: its circuit, its own
/// columns' spans, and where each private input comes from.
#[derive(Clone, Debug)]
pub struct Block {
    circuit: StepCircuit,
    spans: Vec<Span>,
    geometry: MemoryGeometry,
    step_word_count: usize,
    view_variable_words: Vec<(u32, usize)>,
    application_columns: InputColumns,
    stats: Stats,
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

/// One copy's rows as ours, with the counts of one copy, and for each variable whether it has a
/// bit row and whether the rows read it.
struct Planned<'a> {
    plans: Vec<Plan<'a>>,
    stats: Stats,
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
    let mut stats = Stats { r1cs_rows: rows.len(), ..Stats::default() };
    let bits: Vec<Option<u32>> = rows.iter().map(bit_row).collect();
    let mut bit = vec![false; run.variables];
    let chains = sbox_chains(rows, &refs, |v| run.app_aux.contains(&v));
    let mut chain_of: HashMap<usize, Option<(&Form, u32)>> = HashMap::new();
    for ([r2, r4, r6, r7], e, x7) in chains {
        chain_of.extend([(r2, None), (r4, None), (r6, None)]);
        chain_of.insert(r7, Some((e, x7)));
        stats.sbox_intermediates += 3;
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
                stats.sboxes += 1;
            }
            continue;
        }
        if let Some(x) = bits[r] {
            if std::mem::replace(&mut seen[x as usize], true) {
                stats.repeated_bit_rows += 1;
            } else {
                plans.push(Plan::Bit(x));
                stats.bit_rows += 1;
            }
            continue;
        }
        if a.is_constant() || b.is_constant() {
            let linear = if a.is_constant() { c.add_scaled(-a.constant, b) } else { c.add_scaled(-b.constant, a) };
            if linear.is_constant() {
                if linear.constant != Fq::ZERO {
                    return Err(ConvertError::Unsatisfiable { row: r });
                }
                stats.trivial_rows += 1;
            } else {
                plans.push(Plan::Linear(linear));
                stats.linear_rows += 1;
            }
            continue;
        }
        plans.push(Plan::Mul(row));
        stats.products += 1;
    }
    let mut read = vec![false; run.variables];
    for p in &plans {
        p.mark_reads(&mut read);
    }
    stats.unreferenced_private_words = run.app_aux.clone().filter(|&v| refs[v as usize] == 0).count();
    stats.words_read = read.iter().filter(|&&r| r).count();
    Ok(Planned { plans, stats, bit, read })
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

impl Block {
    /// The block of `run`'s application rows on its geometry's step block of the free application
    /// of its state width, with its own columns' spans (the module documentation).
    pub fn new(run: &Run) -> Result<Block, ConvertError> {
        let g = run.geometry;
        let layout = RunWords::new(g);
        if run.op_words != g.op_words() || run.op_fields != op_fields(&g) {
            return Err(ConvertError::Slots);
        }
        let Planned { plans, mut stats, bit, read } = plan(run)?;
        let width = run.app_in.len();
        let words = layout.memory_count() + 2 * width;
        // Each variable read: a view variable on its word, or a private word after the words,
        // the lanes first.
        let mut view = Vec::new();
        let (mut lanes, mut fields) = (Vec::new(), Vec::new());
        for v in (0..run.variables as u32).filter(|&v| read[v as usize]) {
            let at = |r: &core::ops::Range<u32>| (v - r.start) as usize;
            let word = match v {
                v if run.op_slots.contains(&v) => layout.op(0) + at(&run.op_slots),
                v if run.app_in.contains(&v) => layout.memory_count() + at(&run.app_in),
                v if run.app_out.contains(&v) => layout.memory_count() + width + at(&run.app_out),
                v if run.app_aux.contains(&v) => {
                    match span(run, &bit, v) {
                        Span::Lane => lanes.push(v),
                        Span::Field => fields.push(v),
                    }
                    if bit[v as usize] {
                        stats.bits += 1;
                    } else if run.declared_boolean[v as usize] {
                        stats.declared_booleans += 1;
                    }
                    continue;
                }
                v => return Err(ConvertError::View { variable: v }),
            };
            view.push((v, word));
        }
        stats.view_words = view.len();
        let mut column = vec![u32::MAX; run.variables];
        for &(v, word) in &view {
            column[v as usize] = word as u32;
        }
        let mut spans = vec![Span::Lane; lanes.len()];
        spans.resize(lanes.len() + fields.len(), Span::Field);
        let aux: Vec<u32> = lanes.into_iter().chain(fields).collect();
        for (i, &v) in aux.iter().enumerate() {
            column[v as usize] = (words + i) as u32;
        }
        let mut b = StepBuilder::new(Row, 0, words + aux.len());
        let inputs = b.private_inputs();
        let affine = |f: &Form| -> Affine { f.terms.iter().map(|&(v, c)| (inputs[column[v as usize] as usize], c)).collect::<Affine>() + f.constant };
        for p in &plans {
            p.constrain(&mut b, |x| inputs[column[x as usize] as usize].into(), affine);
        }
        let circuit = b.finish(&[]).map_err(ConvertError::Build)?;
        let lane_columns = spans.iter().filter(|&&s| s == Span::Lane).count();
        let stats = Stats { rows: plans.len(), private_inputs: words + aux.len(), lane_columns, field_columns: spans.len() - lane_columns, ..stats };
        Ok(Block { circuit, spans, geometry: g, step_word_count: words, view_variable_words: view, application_columns: InputColumns(aux), stats })
    }

    /// The circuit, of state width 0 on a step's words, to join to the step block.
    pub fn circuit(&self) -> &StepCircuit {
        &self.circuit
    }

    /// Each of the circuit's own columns' span, the application's private words: the joined
    /// block's spans after the step block's ([`JoinedBlock::spans`]).
    pub fn spans(&self) -> &[Span] {
        &self.spans
    }

    /// A step's words, the circuit's first private inputs.
    pub fn words(&self) -> usize {
        self.step_word_count
    }

    /// Each view variable the rows read, with the step's word that holds it.
    pub fn view(&self) -> &[(u32, usize)] {
        &self.view_variable_words
    }

    pub fn stats(&self) -> &Stats {
        &self.stats
    }

    /// The application's shape: its state words, and no private word of the step block's.
    pub fn app(&self) -> AppShape {
        AppShape { width: (self.step_word_count - RunWords::new(self.geometry).memory_count()) / 2, aux: 0 }
    }

    /// A copy of the circuit's cells a step after `memory`'s, Lean's step block of `n` steps of the
    /// run's geometry and state width: `JoinedBlock::new` on the run's geometry, once its words are
    /// the block's.
    pub fn join(&self, memory: LeanBlock, n: usize) -> Result<JoinedBlock, ConvertError> {
        let expected = RunWords::new(self.geometry).chain_count(self.app(), n);
        if memory.words() != expected {
            return Err(ConvertError::Words { expected, found: memory.words() });
        }
        JoinedBlock::new(memory, &self.geometry, n, self.app(), self.circuit.clone()).map_err(ConvertError::Join)
    }

    /// The joined block's private inputs for the run's steps `steps`, a block's: `words`, the step
    /// block's words of those steps ([`Run::witness`]), then each step's application private words
    /// in turn, copied from the step's witness as `T`, never read.
    pub fn private_inputs<T: Word>(&self, run: &Run, steps: Range<usize>, words: &[T]) -> T::Words {
        self.application_columns.collect(run, steps, words)
    }

    /// One step's inputs of the circuit alone: `words`, the step's own words in a step's layout,
    /// then its application private words from the step's witness as `T`.
    pub fn step_inputs<T: Word>(&self, run: &Run, step: usize, words: &[T]) -> T::Words {
        self.application_columns.collect(run, step..step + 1, words)
    }
}

/// The private application columns still needed after the circuit has been joined.
#[derive(Clone, Debug)]
pub(crate) struct InputColumns(Vec<u32>);

impl InputColumns {
    pub(crate) fn collect<T: Word>(&self, run: &Run, steps: Range<usize>, words: &[T]) -> T::Words {
        let mut inputs = T::zeros(words.len() + steps.len() * self.0.len());
        inputs[..words.len()].copy_from_slice(words);
        for (z, out) in run.steps[steps].iter().zip(inputs[words.len()..].chunks_mut(self.0.len().max(1))) {
            for (x, &v) in out.iter_mut().zip(&self.0) {
                *x = T::from(z[v as usize]);
            }
        }
        inputs
    }
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use protogalattice::{ExecuteError, Fq, MemoryGeometry, RunWords, Secret, Span};

    use super::{Block, ConvertError, Stats, bit_row, op_fields};
    use crate::export::{Form, R1csRow, Run, Statement};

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

    fn run(read_x4: bool, steps: Vec<Vec<Fq>>) -> Run {
        let mut declared_boolean = vec![false; VARIABLES];
        declared_boolean[24] = true;
        let statement = Statement { steps: 1, final_ts: 0, final_root: [Fq::ZERO; 4] };
        let (op_words, op_fields) = (GEOMETRY.op_words(), op_fields(&GEOMETRY));
        Run { name: "test".into(), circuit_rows: 15, variables: VARIABLES, rows: rows(read_x4), app_in: 4..6, app_out: 6..8, app_aux: 8..30, op_slots: 30..100, state: vec!["s0".into(), "s1".into()], declared_boolean, steps, geometry: GEOMETRY, op_words, op_fields, ops: Vec::new(), rom: vec![1, 3], ram: Vec::new(), statement }
    }

    /// A step's words whose view words are the witness's, every other word 0.
    fn view_words(block: &Block, z: &[Fq]) -> Vec<Secret<Fq>> {
        let mut words = vec![Fq::ZERO; block.words()];
        for &(v, word) in block.view() {
            words[word] = z[v as usize];
        }
        words.into_iter().map(Secret::new).collect()
    }

    #[test]
    #[ignore = "builds a v1 live prover from the lane package"]
    fn live_batch_rejects_a_ninth_running_claim_before_reading_witnesses() {
        use crate::{Coroutine, live::{CreateContext, LiveError}};
        use protogalattice::compress::CompressError;

        let package = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/lane_package");
        let no_witness = || run(false, vec![Vec::new(); GEOMETRY.n]);
        let interleaving = no_witness();
        let wasm: Vec<_> = (0..8).map(|i| (Coroutine::Utxo(i), no_witness())).collect();
        let context = CreateContext::load_sizes(&package, &[&wasm[0].1], &interleaving).unwrap();
        assert!(matches!(context.prove_public(&wasm[..7], &interleaving, false), Err(LiveError::Input(_))));
        let excess = context.prove_public(&wasm, &interleaving, false);
        assert!(matches!(excess, Err(LiveError::Compression(CompressError::Layout(_)))), "{:?}", excess.err());
    }

    #[test]
    fn change_rejects_incompatible_batches_before_setup() {
        use crate::live::{ChainTransaction, ChangeVerifier, LiveError, change_histories, change_openings, prove_change_chain};
        use crate::{Coroutine, EntryCall, TransactionStatement};
        let missing = std::path::Path::new("missing-package");
        let mut template = run(false, vec![]);
        template.geometry.n = 1;
        template.statement.steps = 0;
        for (n, capacity) in [(4, 1), (1, 0), (0, 1)] {
            for wasm in [true, false] {
                let mut app = template.clone();
                let mut interleaving = template.clone();
                let g = if wasm { &mut app.geometry } else { &mut interleaving.geometry };
                g.n = n;
                g.s_max = capacity;
                let txs = [0, 1, 2].map(|id| ChainTransaction {
                    digest: [id; 32],
                    statement: TransactionStatement {
                        entry: EntryCall { script: [0; 8], arguments: [0; 4] },
                        inputs: vec![], outputs: vec![],
                    },
                    wasm: [Coroutine::Coord(1), Coroutine::Utxo(0), Coroutine::Utxo(1)]
                        .map(|role| (role, app.clone())).to_vec(),
                    interleaving: interleaving.clone(),
                });
                for error in [
                    prove_change_chain(missing, &txs).err(),
                    change_openings(&txs).err(),
                    change_histories(&txs).err(),
                    ChangeVerifier::load(missing, &app, &interleaving).err(),
                ] {
                    assert!(matches!(error, Some(LiveError::Input("invalid joint run length"))), "{error:?}");
                }
            }
        }
    }

    #[test]
    fn change_histories_bind_each_digest_and_both_ram_images() {
        use crate::live::{ChainTransaction, change_histories};
        use crate::{Coroutine, EntryCall, OpSlot, TransactionStatement, transaction_commitment};
        use std::collections::BTreeMap;

        let capture = |names: &[&str], terminal: &[Fq]| {
            let mut capture = run(false, vec![vec![Fq::ZERO; VARIABLES]]);
            capture.geometry.n = 1;
            let width = names.len() as u32;
            capture.app_in = 0..width;
            capture.app_out = width..2 * width;
            capture.app_aux = 2 * width..30;
            capture.state = names.iter().map(|name| name.to_string()).collect();
            capture.rows = vec![row(Form::var(width), Form::var(width), Form::var(width))];
            capture.steps[0][width as usize..2 * width as usize].copy_from_slice(terminal);
            capture.ram = vec![5, 6];
            capture.ops = vec![vec![OpSlot { is_write: true, is_ram: true, vw: 9, ..OpSlot::default() }]];
            capture
        };
        let statement = TransactionStatement {
            entry: EntryCall { script: [0; 8], arguments: [0; 4] },
            inputs: vec![], outputs: vec![],
        };
        let wasm = capture(&[
            "COL_ACTIVATION_FINISHED", "COL_HOST_FRAME_DEPTH", "COL_HOST_AWAITING",
            "COL_HOST_SUSPEND_PENDING", "COL_OBJECT_ACTIVE", "COL_HOST_EVENTS_REMAINING",
            "COL_HOST_EVENT_SLOT_CURSOR", "COL_TRAPPED", "COL_COMM_CHAIN[0]",
            "COL_COMM_CHAIN[1]", "COL_COMM_CHAIN[2]", "COL_COMM_CHAIN[3]",
        ], &[k(1), k(0), k(0), k(0), k(0), k(0), k(0), k(0), k(0), k(0), k(0), k(0)]);
        let roots = BTreeMap::from([(2, [k(0); 4]), (1, [k(0); 4])]);
        let io = transaction_commitment(&statement, &roots).unwrap();
        let interleaving = capture(&[
            "COL_CURR", "COL_CALL_SP", "COL_INSTANCE_DEPTH", "COL_TX_PHASE",
            "COL_IO[0]", "COL_IO[1]", "COL_IO[2]", "COL_IO[3]",
        ], &[k(0), k(0), k(0), k(2), io[0], io[1], io[2], io[3]]);
        let txs = [0, 1, 2].map(|id| ChainTransaction {
            digest: [id; 32], statement: statement.clone(),
            wasm: vec![(Coroutine::Coord(1), wasm.clone()), (Coroutine::Utxo(0), wasm.clone())],
            interleaving: interleaving.clone(),
        });
        let expected = change_histories(&txs).unwrap();
        assert_eq!(expected.len(), 3);
        assert_eq!(expected[0], expected[1]);
        let mut altered = txs.clone();
        altered[1].digest[31] ^= 1;
        let changed = change_histories(&altered).unwrap();
        for lane in 0..3 {
            assert_eq!(changed[lane][0], expected[lane][0]);
            assert_ne!(changed[lane][2][2], expected[lane][2][2]);
        }
        let mut altered = txs.clone();
        altered[1].wasm[0].1.ram[0] ^= 1;
        let changed = change_histories(&altered).unwrap();
        assert_ne!(changed[0][1][0], expected[0][1][0]);
        assert_eq!(changed[0][1][1], expected[0][1][1]);
        assert_ne!(changed[0][2][2], expected[0][2][2]);
        let mut altered = txs.clone();
        altered[1].interleaving.ops[0][0].vw ^= 1;
        let changed = change_histories(&altered).unwrap();
        assert_eq!(changed[2][1][0], expected[2][1][0]);
        assert_ne!(changed[2][1][1], expected[2][1][1]);
        assert_ne!(changed[2][2][2], expected[2][2][2]);
        let mut altered = txs.clone();
        altered[1].wasm[0].1.rom[0] ^= 1;
        assert!(change_histories(&altered).is_err());
        let mut altered = txs;
        altered[1].statement.entry.arguments[0] ^= 1;
        assert!(change_histories(&altered).is_err());
    }

    #[test]
    #[ignore = "proves two streamed steps against the v1 lane package"]
    fn independent_run_binds_terminal_state_and_ram_commitment() {
        use crate::live::{RunProver, RunStart, RunVerifier};
        use protogalattice::{Cpu, OpSlot};

        let package = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/lane_package");
        let mut part = run(false, vec![witness(3, 4)]);
        part.geometry.n = 2;
        part.steps[0][24] = Fq::ZERO;
        part.ops = vec![vec![OpSlot { is_write: true, is_ram: true, vw: 42, ..Default::default() }]];
        let start = RunStart {
            geometry: part.geometry,
            rom: part.rom.clone(),
            ram: vec![1, 3],
            initial: vec![k(3), k(4)],
        };
        let cpu = Cpu::default();
        let prover = RunProver::load(&package, &part, false, None).unwrap();
        let mut fold = prover.start(&cpu, &start).unwrap();
        fold.push(&part).unwrap();
        part.steps[0] = witness(4, 0);
        part.ops[0][0] = OpSlot { pad: true, ..Default::default() };
        fold.push(&part).unwrap();
        let proof = fold.compress(&[k(5), k(0)]).unwrap();
        prover.verifier().verify(&start, &proof).unwrap();
        drop(prover);

        let verifier = RunVerifier::load(&package, &part).unwrap();
        verifier.verify(&start, &proof).unwrap();
        let mut altered = proof.clone();
        altered.final_state[0] += Fq::ONE;
        assert!(verifier.verify(&start, &altered).is_err());
        let mut altered = proof.clone();
        altered.ram_commitment[0] += Fq::ONE;
        assert!(verifier.verify(&start, &altered).is_err());
        let mut altered = start.clone();
        altered.ram[0] ^= 1;
        assert!(verifier.verify(&altered, &proof).is_err());
        let mut altered = start;
        altered.rom[0] ^= 1;
        assert!(verifier.verify(&altered, &proof).is_err());
    }

    #[test]
    fn joint_rows_read_the_actual_operation_and_open_the_application_state() {
        use super::joint::JointBlock;
        use protogalattice::MemoryOperation::{Pad, Read, Store};

        let mut template = run(false, vec![]);
        for i in [3, 4, 36] {
            template.rows.push(row(Form::var(30 + i), Form::constant(Fq::ONE), Form::constant(Fq::ONE)));
        }
        let block = JointBlock::new(&template, protogalattice::JointTransition::Boundary).unwrap();
        let shape = block.shape;
        let ram = [1, 3];
        let run_step = |operation, output| {
            let mut source = witness(3, 4);
            source[24] = Fq::ZERO;
            source[6] = output;
            let state = &source[4..6];
            let inputs: Vec<_> = block.inputs.iter().map(|&v| source[v as usize]).collect();
            let witness = shape.public_witness(&ram, state, &inputs, &[operation]).unwrap();
            let root = shape.root(&ram, state).unwrap();
            block.application.execute(&root, &witness.private_inputs).map(|_| ())
        };
        assert_eq!(run_step(Read { address: 1 }, k(4)), Ok(()));
        for bad in [Pad, Read { address: 0 }, Store { address: 3, value: 2 }] {
            assert_eq!(run_step(bad, k(4)), Err(ExecuteError::Unsatisfied));
        }
        assert_eq!(run_step(Read { address: 1 }, k(5)), Err(ExecuteError::Unsatisfied));
    }

    #[test]
    fn joint_rows_reject_a_rom_of_the_wrong_size() {
        use super::joint::JointBlock;
        use crate::live::LiveError;
        use protogalattice::JointMemoryError;

        let mut template = run(false, vec![]);
        template.rom.truncate(1);
        assert!(matches!(
            JointBlock::new(&template, protogalattice::JointTransition::Boundary),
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
            let mut template = run(false, vec![]);
            template.rows.push(row(Form::var(variable), Form::constant(Fq::ONE), Form::default()));
            assert!(matches!(JointBlock::new(&template, protogalattice::JointTransition::Boundary),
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

    /// Every row kind of the module's table: the counts, the block's sizes and spans, the view's
    /// words, and the block holds on the witness's words and fails on a wrong slot word or a
    /// changed product.
    #[test]
    fn every_row_kind_converts() {
        let s = run(false, vec![witness(3, 4)]);
        let block = Block::new(&s).expect("converts");
        let layout = RunWords::new(GEOMETRY);
        let words = layout.memory_count() + 4;
        let want = Stats {
            r1cs_rows: 15,
            bit_rows: 2,
            repeated_bit_rows: 1,
            linear_rows: 2,
            trivial_rows: 1,
            products: 5,
            sboxes: 1,
            words_read: 19,
            unreferenced_private_words: 5,
            sbox_intermediates: 3,
            view_words: 5,
            bits: 2,
            declared_booleans: 1,
            rows: 10,
            private_inputs: words + 14,
            lane_columns: 3,
            field_columns: 11,
        };
        assert_eq!(block.stats(), &want);
        assert_eq!(block.words(), words, "a step's words, then the application's");
        let (m, op) = (layout.memory_count(), layout.op(0));
        assert_eq!(block.view(), [(4, m), (5, m + 1), (6, m + 2), (7, m + 3), (30, op)], "app_in, app_out and slot 0's pad on their words");
        assert_eq!(block.spans(), [vec![Span::Lane; 3], vec![Span::Field; 11]].concat(), "the lanes first, then the field values");
        let z = witness(3, 4);
        let ws = view_words(&block, &z);
        block.circuit().execute(&[], &block.step_inputs(&s, 0, &ws)).expect("the block holds on the view's words");

        let mut pad = ws.clone();
        pad[op] = Secret::new(Fq::ZERO);
        assert_eq!(block.circuit().execute(&[], &block.step_inputs(&s, 0, &pad)).err(), Some(ExecuteError::Unsatisfied), "a wrong slot word");
        let mut broken = z;
        broken[12] += Fq::ONE;
        let bad = run(false, vec![broken]);
        assert_eq!(block.circuit().execute(&[], &block.step_inputs(&bad, 0, &ws)).err(), Some(ExecuteError::Unsatisfied), "a product changed");
    }

    /// A row that reads a state word or a memory word outside the view is refused, and so are
    /// slots that are not the geometry's.
    #[test]
    fn only_the_view_converts() {
        for v in [0, 100] {
            let mut s = run(false, vec![witness(3, 4)]);
            s.rows.push(row(Form::var(v), Form::constant(k(1)), Form::default()));
            assert_eq!(Block::new(&s).err(), Some(ConvertError::View { variable: v }), "variable {v}");
        }
        let mut s = run(false, vec![]);
        s.op_words += 1;
        assert_eq!(Block::new(&s).err(), Some(ConvertError::Slots), "another slot width");
        let mut s = run(false, vec![]);
        s.op_fields.swap(1, 2);
        assert_eq!(Block::new(&s).err(), Some(ConvertError::Slots), "another field order");
    }

    /// An S-box chain whose `x4` another row reads stays four rows, four products, and a row that
    /// is a nonzero constant is refused.
    #[test]
    fn a_chain_read_elsewhere_stays() {
        let s = run(true, vec![witness(3, 4)]);
        let stats = Block::new(&s).expect("converts").stats().clone();
        assert_eq!((stats.sboxes, stats.sbox_intermediates, stats.products), (0, 0, 9));
        let mut s = run(false, vec![witness(3, 4)]);
        s.rows.push(row(Form::constant(k(1)), Form::constant(k(1)), Form::default()));
        assert_eq!(Block::new(&s).err(), Some(ConvertError::Unsatisfiable { row: 15 }));
    }
}
