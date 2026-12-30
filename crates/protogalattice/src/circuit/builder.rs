//! # The step builder (DR-014, decisions 2 and 10)
//!
//! A caller describes one step of its application once and gets its CCS and an `execute` that
//! fills the assignment, as SuperNeo's `ApplicationBuilder` gives (adapted from
//! `crates/nightstream/src/application/{mod.rs,builder.rs}`, Apache-2.0: columns handed out as
//! variables, affine forms kept sorted by column, gates that each define a new column,
//! `finish(outputs)`, and an `execute` that computes the columns in order and then checks every
//! row).
//!
//! **One source for the assignment.** Every row defines at most one column, linearly, with
//! coefficient 1 in the matrix of the kind's degree-1 term, and reads only columns that the inputs
//! or earlier rows define. So `execute` computes each column from its row's own cells, the ones
//! the pp digest hashes, and then checks every row on those cells.

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::marker::PhantomData;
use core::ops::{Add, Mul, Neg, Sub};

use pgl_arith::Fq;
use pgl_hash::poseidon2::ALPHA;

use crate::ccs::{Ccs, CcsError, Cell, Term, row};

/// A column a builder handed out: an input state coordinate, a private input or a gate's output.
/// Output state columns are never handed out, so no form reads one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Var(u32);

/// An affine form `Σ v·z_col` over a step's columns, the constant on column 0 (Lean's `Form`).
/// Sorted by column with no zero coefficient, so its cells come out in the order of Lean's
/// `formCells`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Affine(Vec<(u32, Fq)>);

impl From<Var> for Affine {
    fn from(v: Var) -> Affine {
        Affine(vec![(v.0, Fq::ONE)])
    }
}

impl From<Fq> for Affine {
    fn from(c: Fq) -> Affine {
        Affine(if c == Fq::ZERO { Vec::new() } else { vec![(0, c)] })
    }
}

/// The form `Σ v·z_col` of terms in any order: a column's coefficients summed and the zero ones
/// dropped, as `+` gives it, in one sort.
impl FromIterator<(Var, Fq)> for Affine {
    fn from_iter<I: IntoIterator<Item = (Var, Fq)>>(terms: I) -> Affine {
        let mut terms: Vec<(u32, Fq)> = terms.into_iter().map(|(v, c)| (v.0, c)).collect();
        terms.sort_unstable_by_key(|&(col, _)| col);
        let mut sum: Vec<(u32, Fq)> = Vec::with_capacity(terms.len());
        for (col, c) in terms {
            match sum.last_mut() {
                Some(last) if last.0 == col => last.1 += c,
                _ => sum.push((col, c)),
            }
        }
        sum.retain(|&(_, c)| c != Fq::ZERO);
        Affine(sum)
    }
}

impl<R: Into<Affine>> Add<R> for Affine {
    type Output = Affine;
    fn add(self, rhs: R) -> Affine {
        let (mut a, mut b) = (self.0, rhs.into().0);
        let (Some(first_a), Some(first_b)) = (a.first(), b.first()) else {
            return Affine(if a.is_empty() { b } else { a });
        };
        if a[a.len() - 1].0 < first_b.0 {
            a.extend(b);
            return Affine(a);
        }
        if b[b.len() - 1].0 < first_a.0 {
            b.extend(a);
            return Affine(b);
        }
        let mut sum = Vec::with_capacity(a.len() + b.len());
        let (mut i, mut j) = (0, 0);
        while i < a.len() && j < b.len() {
            match a[i].0.cmp(&b[j].0) {
                Ordering::Less => {
                    sum.push(a[i]);
                    i += 1;
                }
                Ordering::Greater => {
                    sum.push(b[j]);
                    j += 1;
                }
                Ordering::Equal => {
                    let v = a[i].1 + b[j].1;
                    if v != Fq::ZERO {
                        sum.push((a[i].0, v));
                    }
                    i += 1;
                    j += 1;
                }
            }
        }
        sum.extend_from_slice(&a[i..]);
        sum.extend_from_slice(&b[j..]);
        Affine(sum)
    }
}

impl<R: Into<Affine>> Sub<R> for Affine {
    type Output = Affine;
    fn sub(self, rhs: R) -> Affine {
        self + -rhs.into()
    }
}

impl Neg for Affine {
    type Output = Affine;
    fn neg(self) -> Affine {
        Affine(self.0.into_iter().map(|(col, v)| (col, -v)).collect())
    }
}

impl Mul<Fq> for Affine {
    type Output = Affine;
    fn mul(self, c: Fq) -> Affine {
        if c == Fq::ZERO {
            return Affine::default();
        }
        Affine(self.0.into_iter().map(|(col, v)| (col, v * c)).collect())
    }
}

impl<R: Into<Affine>> Add<R> for Var {
    type Output = Affine;
    fn add(self, rhs: R) -> Affine {
        Affine::from(self) + rhs
    }
}

impl<R: Into<Affine>> Sub<R> for Var {
    type Output = Affine;
    fn sub(self, rhs: R) -> Affine {
        Affine::from(self) - rhs
    }
}

impl Mul<Fq> for Var {
    type Output = Affine;
    fn mul(self, c: Fq) -> Affine {
        Affine::from(self) * c
    }
}

mod sealed {
    use alloc::vec::Vec;

    use crate::ccs::Term;

    pub trait Sealed {
        /// The matrix of the kind's degree-1 term.
        const LINEAR: u32;
        fn terms() -> Vec<Term>;
    }
}

/// The shape of every row of a step's CCS. Sealed: v1's are [`Row`] and [`Pow7`].
pub trait RowKind: sealed::Sealed {}

/// The row `a·b + s^7 = c` (DR-032), SuperNeo's gate, the row of `F'` and of every IVC
/// application. Its matrices are `[A, B, C, S]` and its terms `(1, [0, 1])`, `(−1, [2])` and
/// `(1, [3; 7])`, so row `r` reads `(A z)_r (B z)_r − (C z)_r + (S z)_r^7`. Its gates are `mul`
/// and `square`, which leave `S` empty, and `pow7`, which leaves `A` and `B` empty.
#[derive(Clone, Copy, Debug)]
pub struct Row;

/// DR-009's rows: matrices `[M₀, M₁]`, terms `(1, [1])` and `(−1, [0; 7])`, so row `r` reads
/// `(M₁ z)_r − (M₀ z)_r^7`. Its gate is `pow7`, Poseidon2's S-box.
#[derive(Clone, Copy, Debug)]
pub struct Pow7;

impl sealed::Sealed for Row {
    const LINEAR: u32 = row::C;
    fn terms() -> Vec<Term> {
        row::terms()
    }
}

impl sealed::Sealed for Pow7 {
    const LINEAR: u32 = 1;
    fn terms() -> Vec<Term> {
        vec![Term { coeff: Fq::ONE, mats: vec![1] }, Term { coeff: -Fq::ONE, mats: vec![0; ALPHA as usize] }]
    }
}

impl RowKind for Row {}
impl RowKind for Pow7 {}

/// Why `finish` built no circuit.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BuildError {
    /// `finish` takes one form per output state coordinate.
    OutputCount { expected: usize, found: usize },
    /// A form read a column outside the ones the builder had handed out when the form was used:
    /// an output state column, or a later column (such as another builder's).
    ForeignColumn { col: u32 },
    /// The padded sizes are not a v1 application (`MAX_LOG_SIZE`).
    Ccs(CcsError),
}

/// One step of an application, being described.
///
/// **Columns** follow DR-014: 0 is the constant 1, `1..=w` the input state, `w+1..=2w` the output
/// state, then the private inputs, then one column per gate in call order. **Rows** follow the
/// calls: one per gate or assertion, then one per output coordinate. `finish` pads both to one
/// power of two, the larger, as `Ccs::from_r1cs` does, so its `ccsWords` are a square CCS's, and
/// the step on the lane cube pads its rows to the lanes (`LaneSetup`).
///
/// **One builder, two CCS shapes.** The [`RowKind`] fixes the terms: [`Row`],
/// `(A z)∘(B z) − C z + (S z)^7`, with the gates `mul`, `square` and `pow7`,
/// and [`Pow7`], `M₁ z − (M₀ z)^7` (DR-009's circuit), with the gate `pow7`. Each kind has one
/// degree-1 term, whose matrix holds a gate's new column and every linear row (an assertion, an
/// output). A gate the kind cannot express is not a method of its builder.
///
/// Gates and assertions cannot fail; `finish` reports the first problem.
#[derive(Debug)]
pub struct StepBuilder<K: RowKind> {
    kind: PhantomData<K>,
    state_width: usize,
    private_inputs: usize,
    /// The next free column.
    next: usize,
    matrices: Vec<Vec<Cell>>,
    /// Per row, the column it defines; `None` for an assertion.
    defines: Vec<Option<u32>>,
    /// The first column a form read before it was handed out.
    foreign: Option<u32>,
}

/// Column `c` as a variable. A builder past `u32` columns fails `finish`'s size check.
fn var(c: usize) -> Var {
    Var(c as u32)
}

/// `n` rounded up to a power of two, at least 2.
fn padded(n: usize) -> usize {
    n.checked_next_power_of_two().map_or(usize::MAX, |p| p.max(2))
}

impl<K: RowKind> StepBuilder<K> {
    /// A step of `kind` on a state of `state_width` coordinates, with `private_inputs` private
    /// inputs.
    pub fn new(_kind: K, state_width: usize, private_inputs: usize) -> StepBuilder<K> {
        let matrices = K::terms().iter().flat_map(|t| t.mats.iter()).max().map_or(0, |&l| l as usize + 1);
        StepBuilder {
            kind: PhantomData,
            state_width,
            private_inputs,
            next: state_width.saturating_mul(2).saturating_add(private_inputs).saturating_add(1),
            matrices: vec![Vec::new(); matrices],
            defines: Vec::new(),
            foreign: None,
        }
    }

    /// The input state's columns, `1..=w`.
    pub fn input_state(&self) -> Vec<Var> {
        (1..=self.state_width).map(var).collect()
    }

    /// The private inputs' columns, from `1 + 2w`.
    pub fn private_inputs(&self) -> Vec<Var> {
        let first = 1 + 2 * self.state_width;
        (first..first + self.private_inputs).map(var).collect()
    }

    /// The row `a − b = 0`, in the degree-1 term's matrix. It defines no column.
    pub fn assert_eq(&mut self, a: impl Into<Affine>, b: impl Into<Affine>) {
        let form = a.into() - b;
        self.check_reads(&form);
        self.row(&[(K::LINEAR, &form)], None);
    }

    /// Output state coordinate `i` is `outputs[i]`, a form of the columns handed out: one row
    /// each, after every other row. Then pad and build the CCS. A state column may go unread, since
    /// in an IVC run `F'`'s state hash binds the whole state (DR-018, amending DR-014's decision 2).
    pub fn finish(mut self, outputs: &[Affine]) -> Result<StepCircuit, BuildError> {
        let w = self.state_width;
        if outputs.len() != w {
            return Err(BuildError::OutputCount { expected: w, found: outputs.len() });
        }
        for (i, o) in outputs.iter().enumerate() {
            self.check_reads(o);
            let out = var(1 + w + i);
            self.row(&[(K::LINEAR, &(Affine::from(out) - o.clone()))], Some(out.0));
        }
        if let Some(col) = self.foreign {
            return Err(BuildError::ForeignColumn { col });
        }
        let terms = K::terms();
        let linear = terms.iter().find(|t| t.mats == [K::LINEAR]).expect("a row kind has its degree-1 term").coeff;
        let ccs = Ccs::new(padded(self.defines.len()), padded(self.next), self.matrices, terms, w).map_err(BuildError::Ccs)?;
        Ok(StepCircuit {
            ccs,
            columns: self.next,
            private_inputs: self.private_inputs,
            defines: self.defines,
            solve: -linear.inv(),
            #[cfg(all(feature = "prover", feature = "compress", target_arch = "x86_64"))]
            gate_plan: Default::default(),
        })
    }

    /// A new column `v` and its row, with each input form in its matrix and `v + rest` in the
    /// degree-1 term's.
    fn gate(&mut self, inputs: &[(u32, &Affine)], rest: Affine) -> Var {
        for (_, form) in inputs {
            self.check_reads(form);
        }
        self.check_reads(&rest);
        let v = var(self.next);
        self.next = self.next.saturating_add(1);
        let column = rest + v;
        let mut forms = inputs.to_vec();
        forms.push((K::LINEAR, &column));
        self.row(&forms, Some(v.0));
        v
    }

    /// Notes the first column `form` reads that is not handed out yet, or is an output column.
    fn check_reads(&mut self, form: &Affine) {
        let (w, next) = (self.state_width, self.next);
        let foreign = form.0.iter().map(|&(col, _)| col).find(|&c| c as usize >= next || (w < c as usize && c as usize <= 2 * w));
        self.foreign = self.foreign.or(foreign);
    }

    /// Appends one row: each form's cells in its matrix, by increasing column.
    fn row(&mut self, forms: &[(u32, &Affine)], defines: Option<u32>) {
        let row = self.defines.len() as u32;
        for &(l, form) in forms {
            self.matrices[l as usize].extend(form.0.iter().map(|&(col, val)| Cell { row, col, val }));
        }
        self.defines.push(defines);
    }
}

impl StepBuilder<Row> {
    /// A new column `v = a·b`, in one row, with `a` in A, `b` in B and `v` in C (Lean's
    /// `Row.product`).
    pub fn mul(&mut self, a: impl Into<Affine>, b: impl Into<Affine>) -> Var {
        let (a, b) = (a.into(), b.into());
        self.gate(&[(row::A, &a), (row::B, &b)], Affine::default())
    }

    /// A new column `v = a^7`, in one row, with `a` in S and `v` in C (Lean's `Row.pow7`).
    /// Poseidon2's S-box is one (Lean's `sboxRow`).
    pub fn pow7(&mut self, a: impl Into<Affine>) -> Var {
        let a = a.into();
        self.gate(&[(row::S, &a)], Affine::default())
    }

    /// A new column `v = a·a`, in one row, with `a` in A and in B and `v` in C.
    pub fn square(&mut self, a: impl Into<Affine>) -> Var {
        let a = a.into();
        self.mul(a.clone(), a)
    }

    /// The row `a·b = c` on columns already handed out, defining none (Lean's `Row.product` with
    /// `z = c`): `a` in A, `b` in B and `c` in C. With `a = b = c = x` it is `Row.bit x`, and with
    /// `c = 0` `Row.zeroProduct a b`.
    pub fn assert_mul(&mut self, a: impl Into<Affine>, b: impl Into<Affine>, c: impl Into<Affine>) {
        let (a, b, c) = (a.into(), b.into(), c.into());
        for form in [&a, &b, &c] {
            self.check_reads(form);
        }
        self.row(&[(row::A, &a), (row::B, &b), (row::C, &c)], None);
    }

    /// The row `a^7 = c` on columns already handed out, defining none (Lean's `Row.pow7` with
    /// `y = c`): `a` in S and `c` in C.
    pub fn assert_pow7(&mut self, a: impl Into<Affine>, c: impl Into<Affine>) {
        let (a, c) = (a.into(), c.into());
        for form in [&a, &c] {
            self.check_reads(form);
        }
        self.row(&[(row::C, &c), (row::S, &a)], None);
    }
}

impl StepBuilder<Pow7> {
    /// A new column `v = a^7`: the row `v − a^7`, with `a` in M₀ and `v` in M₁ (an S-box).
    pub fn pow7(&mut self, a: impl Into<Affine>) -> Var {
        let a = a.into();
        self.gate(&[(0, &a)], Affine::default())
    }
}

/// A step's circuit: its CCS, and how the prover's `execute` fills an assignment for it.
#[derive(Clone, Debug)]
#[cfg_attr(not(feature = "prover"), expect(dead_code, reason = "read by `execute`, which only the prover has"))]
pub struct StepCircuit {
    ccs: Ccs,
    /// The columns used, before padding: the constant, both states, the private inputs and one
    /// per gate.
    columns: usize,
    private_inputs: usize,
    /// Per used row, the column it defines; `None` for an assertion.
    defines: Vec<Option<u32>>,
    /// `−1/c` for the degree-1 term's coefficient `c`. A row that defines `z_v` reads `c·z_v + r`,
    /// so `z_v = −r/c`, where `r` is the row's value while `z_v` is still 0.
    solve: Fq,
    #[cfg(all(feature = "prover", feature = "compress", target_arch = "x86_64"))]
    gate_plan: alloc::sync::Arc<std::sync::OnceLock<Option<GatePlan>>>,
}

#[cfg(all(feature = "prover", feature = "compress", target_arch = "x86_64"))]
#[derive(Debug)]
struct GatePlan {
    groups: Vec<GateGroup>,
    columns: Vec<u32>,
    factors: Vec<Fq>,
}

#[cfg(all(feature = "prover", feature = "compress", target_arch = "x86_64"))]
#[derive(Debug)]
enum GateGroup {
    Product(u32),
    Powers { width: u32, count: u32 },
}

impl StepCircuit {
    /// The step's own CCS, which a run without recursion sets up on and a light client builds its
    /// summary from. An IVC application sets up on its assembly's CCS instead
    /// ([`LaneAssembly::to_ccs`](crate::LaneAssembly::to_ccs)).
    pub fn ccs(&self) -> &Ccs {
        &self.ccs
    }

    /// The rows used, before padding: one per gate, assertion and output coordinate.
    pub(crate) fn rows(&self) -> usize {
        self.defines.len()
    }

    /// The columns used, before padding.
    pub(crate) fn columns(&self) -> usize {
        self.columns
    }

    /// This circuit with other cells, on the same sizes and terms: the assembler's tests break
    /// one invariant of `StepBuilder`'s at a time.
    #[cfg(test)]
    pub(crate) fn with_matrices(&self, matrices: Vec<Vec<Cell>>) -> StepCircuit {
        let s = self.ccs.summary();
        let ccs = Ccs::new(1 << s.log_size(), self.ccs.assignment_len(), matrices, s.terms().to_vec(), s.state_width() as usize).expect("cells inside the padded sizes");
        StepCircuit {
            ccs,
            #[cfg(all(feature = "prover", feature = "compress", target_arch = "x86_64"))]
            gate_plan: Default::default(),
            ..self.clone()
        }
    }
}

#[cfg(feature = "prover")]
pub use prover_side::ExecuteError;

#[cfg(feature = "prover")]
mod prover_side {
    use subtle::Choice;

    use super::*;
    use crate::backend::{Assignment, Reason, Secret, SecretVec};
    use crate::ccs::combine;

    /// Why `execute` returned no assignment.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[non_exhaustive]
    pub enum ExecuteError {
        /// The input state does not have `w` values.
        InputStateLength { expected: usize, found: usize },
        /// Not as many private inputs as the builder declared.
        PrivateInputsLength { expected: usize, found: usize },
        /// Some row does not hold, such as an assertion the inputs break. Which one is not revealed.
        Unsatisfied,
    }

    impl StepCircuit {
        /// The assignment for the public `input_state` (`w` values) and the secret
        /// `private_inputs`: the constant, both states, the private inputs and every gate's
        /// column, `Setup::assignment_len` values with zeros past the used columns. It computes
        /// with `Secret<Fq>`, branching only on the circuit's structure, and fails rather than
        /// return an assignment that misses a row of `self.ccs()`. That one bit is all it reveals.
        pub fn execute(&self, input_state: &[Fq], private_inputs: &[Secret<Fq>]) -> Result<Assignment, ExecuteError> {
            let summary = self.ccs.summary();
            let w = summary.state_width() as usize;
            if input_state.len() != w {
                return Err(ExecuteError::InputStateLength { expected: w, found: input_state.len() });
            }
            if private_inputs.len() != self.private_inputs {
                return Err(ExecuteError::PrivateInputsLength { expected: self.private_inputs, found: private_inputs.len() });
            }
            let mut z = SecretVec::zeros(self.ccs.assignment_len());
            z[0] = Secret::new(Fq::ONE);
            for (zc, &x) in z[1..=w].iter_mut().zip(input_state) {
                *zc = Secret::new(x);
            }
            z[1 + 2 * w..][..private_inputs.len()].copy_from_slice(private_inputs);

            let (matrices, terms) = (self.ccs.matrices(), summary.terms());
            let fixed_row = matrices.len() == 4 && terms == crate::ccs::row::terms();
            if cfg!(target_arch = "x86_64") && fixed_row {
                self.solve_fixed_rows(&mut z, w);
            } else if self.defines.iter().any(Option::is_some) {
                let mut rows = RowCursor::new(matrices.len());
                let mut y = SecretVec::zeros(matrices.len());
                for (row, &defines) in self.defines.iter().enumerate() {
                    if let Some(col) = defines {
                        rows.advance_to(row as u32, matrices);
                        let has_s = rows.next(matrices, &z, &mut y);
                        let residual = if fixed_row {
                            eval_fixed_row(&y, has_s)
                        } else {
                            combine(terms, &y)
                        };
                        z[col as usize] = residual * self.solve;
                    }
                }
            }

            let threads = crate::support::par::threads_for(crate::support::par::threads(), self.defines.len(), 1024);
            let satisfied = if fixed_row {
                crate::circuit::fprime::package::check_application_rows(matrices, terms, &z, self.defines.len(), threads)
            } else {
                crate::backend::split(
                    threads,
                    self.defines.len(),
                    || Secret::new(Choice::from(1)),
                    |ok, range| {
                        let mut rows = RowCursor {
                            row: range.start as u32,
                            at: matrices.iter().map(|cells| cells.partition_point(|cell| (cell.row as usize) < range.start)).collect(),
                        };
                        let mut y = SecretVec::zeros(matrices.len());
                        for _ in range {
                            rows.next(matrices, &z, &mut y);
                            *ok = *ok & combine(terms, &y).ct_eq(Fq::ZERO);
                        }
                    },
                    |left, right| left & right,
                )
            };
            if !bool::from(satisfied.declassify(Reason::Satisfied)) {
                return Err(ExecuteError::Unsatisfied);
            }
            Ok(z)
        }

        fn solve_fixed_rows(&self, z: &mut [Secret<Fq>], width: usize) {
            let [a, b, c, s] = self.ccs.matrices() else { unreachable!() };
            let (gates, outputs) = self.defines.split_at(self.defines.len() - width);
            self.solve_gates(gates, [a, b, s], z);
            let mut c = c.as_slice();
            for (i, col) in outputs.iter().enumerate() {
                let row = (gates.len() + i) as u32;
                z[col.expect("output column") as usize] = -dot(take_row(&mut c, row), z);
            }
        }

        fn solve_gates(&self, gates: &[Option<u32>], [mut a, mut b, mut s]: [&[Cell]; 3], z: &mut [Secret<Fq>]) {
            #[cfg(all(feature = "compress", target_arch = "x86_64"))]
            if let Some(plan) = self.gate_plan.get_or_init(|| GatePlan::compile(gates, s, 64 << 20)) {
                let first = 1 + 2 * self.ccs.summary().state_width() as usize + self.private_inputs;
                plan.solve(a, b, z, first);
                return;
            }
            for (row, &column) in gates.iter().enumerate() {
                let Some(col) = column else { continue };
                let row = row as u32;
                let power = take_row(&mut s, row);
                z[col as usize] = if power.is_empty() {
                    product(&mut a, &mut b, row, z)
                } else {
                    seventh_power(dot(power, z))
                };
            }
        }
    }

    #[cfg(all(feature = "compress", target_arch = "x86_64"))]
    impl GatePlan {
        fn compile(gates: &[Option<u32>], s: &[Cell], budget: usize) -> Option<Self> {
            let entries = || {
                let mut cells = s;
                gates.iter().enumerate().filter_map(move |(row, col)| {
                    col.map(|_| (row as u32, take_row(&mut cells, row as u32)))
                })
            };
            let same = |a: &[Cell], b: &[Cell]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.col == y.col);
            let (mut groups, mut columns, mut factors) = (0usize, 0usize, 0usize);
            let mut last = &[][..];
            for (_, power) in entries() {
                if power.is_empty() || !same(last, power) {
                    groups += 1;
                    columns += power.len();
                }
                factors += power.len();
                last = power;
            }
            let bytes = size_of::<Self>() + groups * size_of::<GateGroup>() + columns * size_of::<u32>() + factors * size_of::<Fq>();
            if factors == 0 || bytes > budget {
                return None;
            }
            let mut plan = Self {
                groups: Vec::with_capacity(groups),
                columns: Vec::with_capacity(columns),
                factors: Vec::with_capacity(factors),
            };
            let mut last = &[][..];
            for (row, power) in entries() {
                if power.is_empty() {
                    plan.groups.push(GateGroup::Product(row));
                } else if same(last, power) {
                    let Some(GateGroup::Powers { count, .. }) = plan.groups.last_mut() else { unreachable!() };
                    *count += 1;
                } else {
                    plan.groups.push(GateGroup::Powers { width: power.len() as u32, count: 1 });
                    plan.columns.extend(power.iter().map(|cell| cell.col));
                }
                plan.factors.extend(power.iter().map(|cell| cell.val));
                last = power;
            }
            Some(plan)
        }

        fn solve(&self, mut a: &[Cell], mut b: &[Cell], z: &mut [Secret<Fq>], mut next: usize) {
            const GATHER_MIN_WIDTH: usize = 32;
            const GATHER_MIN_COUNT: usize = 2;
            let (mut columns, mut factors) = (self.columns.as_slice(), self.factors.as_slice());
            for group in &self.groups {
                match *group {
                    GateGroup::Product(row) => {
                        z[next] = product(&mut a, &mut b, row, z);
                        next += 1;
                    }
                    GateGroup::Powers { width, count } => {
                        let (width, count) = (width as usize, count as usize);
                        let (cols, rest) = columns.split_at(width);
                        columns = rest;
                        let (weights, rest) = factors.split_at(width * count);
                        factors = rest;
                        let (known, tail) = z.split_at_mut(next);
                        let out = &mut tail[..count];
                        let rows = weights.chunks_exact(width);
                        if width >= GATHER_MIN_WIDTH && count >= GATHER_MIN_COUNT {
                            crate::backend::direct::fill_patterned_rows(known, rows.map(|row| (cols, row)), out, true);
                        } else {
                            for (dst, row) in out.iter_mut().zip(rows) {
                                *dst = Secret::matrix_row(known, cols.iter().copied().zip(row.iter().copied()));
                            }
                        }
                        for v in out {
                            *v = seventh_power(*v);
                        }
                        next += count;
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn product(a: &mut &[Cell], b: &mut &[Cell], row: u32, z: &[Secret<Fq>]) -> Secret<Fq> {
        let lhs = dot(take_row(a, row), z);
        match take_row(b, row) {
            [cell] if cell.col == 0 && cell.val == Fq::ONE => lhs,
            rhs => lhs * dot(rhs, z),
        }
    }

    #[inline(always)]
    fn seventh_power(x: Secret<Fq>) -> Secret<Fq> {
        let cube = (x * x) * x;
        (cube * cube) * x
    }

    #[inline(always)]
    fn take_row<'a>(cells: &mut &'a [Cell], row: u32) -> &'a [Cell] {
        if cells.first().is_some_and(|c| c.row < row) {
            if cells.get(64).is_some_and(|c| c.row < row) {
                *cells = &cells[cells.partition_point(|c| c.row < row)..];
            } else {
                while cells.first().is_some_and(|c| c.row < row) {
                    *cells = &cells[1..];
                }
            }
        }
        let mut len = 0;
        while cells.get(len).is_some_and(|c| c.row == row) {
            len += 1;
        }
        let (current, rest) = cells.split_at(len);
        *cells = rest;
        current
    }

    #[inline(always)]
    fn dot(cells: &[Cell], z: &[Secret<Fq>]) -> Secret<Fq> {
        #[cfg(feature = "compress")]
        {
            Secret::matrix_row(z, cells.iter().map(|cell| (cell.col, cell.val)))
        }
        #[cfg(not(feature = "compress"))]
        cells.iter().fold(Secret::new(Fq::ZERO), |sum, cell| {
            let x = z[cell.col as usize];
            if cell.val == Fq::ONE {
                sum + x
            } else if cell.val == -Fq::ONE {
                sum - x
            } else {
                sum + x * cell.val
            }
        })
    }

    #[cfg(all(feature = "compress", target_arch = "x86_64"))]
    #[test]
    fn repeated_power_columns_match_sparse_execution_for_fresh_witnesses() {
        for width in [1, 31, 32, 33, 256, 512, 513] {
            let mut builder = StepBuilder::new(Row, 1, width);
            let vars = builder.private_inputs();
            let state = builder.input_state()[0];
            let form: Affine = vars.iter().enumerate().map(|(i, &v)| (v, -Fq::reduce(i as u64 + 1))).collect();
            let a = builder.pow7(form.clone());
            builder.assert_pow7(state, Fq::ONE);
            let b = builder.pow7(form.clone() * Fq::reduce(3));
            let c = builder.pow7(form - vars[0] * -Fq::ONE + a);
            let product = builder.mul(b, c);
            let step = builder.finish(&[product + a]).unwrap();
            let sparse = step.with_matrices(step.ccs.matrices().to_vec());
            let gates = &sparse.defines[..sparse.defines.len() - 1];
            let s = &sparse.ccs.matrices()[row::S as usize];
            assert!(sparse.gate_plan.get_or_init(|| GatePlan::compile(gates, s, 0)).is_none());
            for seed in [0, 1, 19] {
                let witness: Vec<_> = (0..width).map(|i| Secret::new(-Fq::reduce(seed + i as u64))).collect();
                let expected = sparse.execute(&[Fq::ONE], &witness).unwrap();
                let actual = step.execute(&[Fq::ONE], &witness).unwrap();
                for (&x, &y) in actual.iter().zip(expected.iter()) {
                    assert!((x - y).ct_eq(Fq::ZERO).verdict());
                }
                assert_eq!(step.execute(&[Fq::ZERO], &witness).unwrap_err(), ExecuteError::Unsatisfied);
            }
            assert!(step.gate_plan.get().unwrap().is_some());
        }
    }

    #[test]
    fn fixed_rows_match_direct_evaluation_across_assertion_gaps() {
        for gap in [0, 1, 63, 64, 65, 1024] {
            let mut builder = StepBuilder::new(Row, 2, 1);
            let x = builder.input_state()[0];
            let witness = builder.private_inputs()[0];
            let scaled = builder.mul(x * Fq::reduce(3) - witness, Fq::ONE);
            for _ in 0..gap {
                builder.assert_mul(x, x, witness);
                builder.assert_pow7(Fq::ONE, Fq::ONE);
            }
            let power = builder.pow7(scaled + witness);
            let product = builder.mul(power, scaled - x);
            let zero = builder.pow7(Fq::ZERO);
            let empty = builder.mul(Fq::ZERO, witness);
            let step = builder.finish(&[product - x + witness, zero + empty]).unwrap();
            let mut z = SecretVec::zeros(step.ccs.assignment_len());
            let x = Fq::reduce(7);
            let witness = x * x;
            z[0] = Secret::new(Fq::ONE);
            z[1] = Secret::new(x);
            z[5] = Secret::new(witness);
            step.solve_fixed_rows(&mut z, 2);
            let scaled = x * Fq::reduce(3) - witness;
            let power = (scaled + witness).pow(7);
            let product = power * (scaled - x);
            let expected = [Fq::ONE, x, Fq::ZERO, product - x + witness, Fq::ZERO, witness, scaled, power, product, Fq::ZERO, Fq::ZERO];
            for (actual, expected) in z.iter().zip(expected) {
                assert!(actual.ct_eq(expected).verdict());
            }
        }
    }

    #[inline(always)]
    fn eval_fixed_row(y: &[Secret<Fq>], has_s: bool) -> Secret<Fq> {
        let mut residual = y[0] * y[1] - y[2];
        if has_s {
            let s = y[3];
            let s3 = (s * s) * s;
            residual = residual + (s3 * s3) * s;
        }
        residual
    }

    /// Walks the rows in order over matrices whose cells are sorted by row, as the builder emits
    /// them.
    struct RowCursor {
        row: u32,
        at: Vec<usize>,
    }

    impl RowCursor {
        fn new(matrices: usize) -> RowCursor {
            RowCursor { row: 0, at: vec![0; matrices] }
        }

        fn advance_to(&mut self, row: u32, matrices: &[Vec<Cell>]) {
            if row == self.row {
                return;
            }
            for (cells, at) in matrices.iter().zip(&mut self.at) {
                if row - self.row >= 64 {
                    *at += cells[*at..].partition_point(|c| c.row < row);
                } else {
                    while cells.get(*at).is_some_and(|c| c.row < row) {
                        *at += 1;
                    }
                }
            }
            self.row = row;
        }

        /// `y[l] = (M_l z)_row` for every matrix `l`, at the next row. Returns whether matrix 3 had a cell.
        #[inline(always)]
        fn next(&mut self, matrices: &[Vec<Cell>], z: &[Secret<Fq>], y: &mut [Secret<Fq>]) -> bool {
            let row = self.row;
            let mut has_s = false;
            for (l, ((cells, at), yl)) in matrices.iter().zip(&mut self.at).zip(y.iter_mut()).enumerate() {
                let mut sum = Secret::new(Fq::ZERO);
                let start = *at;
                let mut i = start;
                while let Some(c) = cells.get(i) {
                    if c.row != row {
                        break;
                    }
                    let x = z[c.col as usize];
                    sum = if c.val == Fq::ONE {
                        sum + x
                    } else if c.val == -Fq::ONE {
                        sum - x
                    } else {
                        sum + x * c.val
                    };
                    i += 1;
                }
                if l == 3 && i != start {
                    has_s = true;
                }
                *at = i;
                *yl = sum;
            }
            self.row = row + 1;
            has_s
        }
    }
}
