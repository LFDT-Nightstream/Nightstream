//! # The witness program (`witness.bin`, `Recipe.values`)
//!
//! `witness.bin` is 8-byte little-endian words: the batches in order, each its first circuit
//! column, its column count and its recipe. A recipe is `0` and an expression per column, or `1`
//! and Poseidon2's S-box trace on 16 input forms, one column per S-box (`x⁷`).
//! A form is its constant, its term count, then each term's column and coefficient. An expression
//! is a tag and its parts: `0` a constant, `1` a form, `2` `+`, `3` `−`, `4` `·`, `5` a power (the
//! exponent, then the base), `6` a finite sum (the count, then each summand), and `7` `Fin.ofNat`
//! of the base's natural number after a list of steps (the count, then each step as `0` and a
//! divisor or `1` and a modulus, with Lean's `n / 0 = 0` and `n % 0 = n`), then the base, and `8`
//! `Expr.ofLimbs`, the same of the natural number whose base-q digits are its limbs, least
//! significant first (the limb count, the step count, the steps, then each limb). That number is
//! below `q^5` (DR-023's challenge draw); the loader rejects more than five limbs and a divisor or
//! modulus of 0.

use alloc::boxed::Box;
use alloc::vec::Vec;

use pgl_arith::ring::pow;
use pgl_arith::{DRAW, Fq};
use pgl_hash::poseidon2::{self, CONSTANT_COUNT, WIDTH};

use super::PackageError;
use super::rows::Value;
use crate::support::wire::Reader;

/// How deep an expression may nest. v1's program reaches 5 (measured, 2026-11-05). The bound
/// keeps the parser's recursion short on any input.
const MAX_DEPTH: usize = 32;

/// A trace's columns: one per S-box, one S-box per round constant.
const TRACE_COLUMNS: usize = CONSTANT_COUNT;

/// A witness program's batches, the first starting at column `start` and each where the last ended,
/// every value reading only the columns before its batch, and the column after the last batch.
pub(super) fn parse_program(witness: &[u8], start: usize) -> Result<(Vec<Recipe>, usize), PackageError> {
    let mut p = Parser { r: Reader::raw(witness), start, batch: 0 };
    let mut recipes = Vec::new();
    while !p.r.is_empty() {
        p.batch = recipes.len();
        if p.index()? != p.start {
            return Err(p.bad());
        }
        let count = p.index()?;
        let recipe = match p.r.word()?.get() {
            0 => {
                let mut exprs = Vec::new();
                for _ in 0..count {
                    exprs.push(p.expr(0)?);
                }
                Recipe::Exprs(exprs)
            }
            1 if count == TRACE_COLUMNS && p.index()? == WIDTH => {
                let forms = (0..WIDTH).map(|_| p.form()).collect::<Result<Vec<_>, _>>()?;
                Recipe::Trace(Box::new(forms.try_into().expect("16 forms")))
            }
            _ => return Err(p.bad()),
        };
        p.start = p.start.checked_add(count).ok_or(p.bad())?;
        recipes.push(recipe);
    }
    Ok((recipes, p.start))
}

/// One batch's values.
#[derive(Clone, Debug)]
pub(super) enum Recipe {
    Exprs(Vec<Expr>),
    Trace(Box<[Form; WIDTH]>),
}

impl Recipe {
    /// Write the batch's values into the circuit's columns `c` from column `at`, every column
    /// before it filled, and return the column after them.
    pub(super) fn run<V: Value>(&self, c: &mut [V], mut at: usize) -> usize {
        match self {
            Recipe::Exprs(exprs) => {
                for e in exprs {
                    let v = e.eval(c);
                    c[at] = v;
                    at += 1;
                }
            }
            Recipe::Trace(forms) => {
                let mut state = forms.each_ref().map(|f| f.eval(c));
                poseidon2::permute_with(&mut state, &mut |x| {
                    let y = poseidon2::sbox(x);
                    c[at] = y;
                    at += 1;
                    y
                });
            }
        }
        at
    }

    /// Does the batch use the arithmetic alone, no natural-number step, and read no column of
    /// `cols`?
    pub(super) fn arithmetic_without(&self, cols: &core::ops::Range<usize>) -> bool {
        match self {
            Recipe::Exprs(exprs) => exprs.iter().all(|e| e.arithmetic_without(cols)),
            Recipe::Trace(forms) => forms.iter().all(|f| f.reads_none(cols)),
        }
    }
}

/// `c + Σ a_i · z_{col_i}` over the columns before its batch.
#[derive(Clone, Debug)]
pub(super) struct Form {
    constant: Fq,
    pub(super) terms: Vec<(u32, Fq)>,
}

impl Form {
    pub(super) fn eval<V: Value>(&self, c: &[V]) -> V {
        self.terms.iter().fold(V::from(self.constant), |acc, &(col, a)| {
            let x = c[col as usize];
            if a == Fq::ONE {
                acc + x
            } else if a == -Fq::ONE {
                acc - x
            } else {
                acc + x * a
            }
        })
    }

    fn reads_none(&self, cols: &core::ops::Range<usize>) -> bool {
        self.terms.iter().all(|&(col, _)| !cols.contains(&(col as usize)))
    }
}

#[derive(Clone, Debug)]
pub(super) enum Expr {
    Const(Fq),
    Form(Form),
    Add(Box<[Expr; 2]>),
    Sub(Box<[Expr; 2]>),
    Mul(Box<[Expr; 2]>),
    Pow(Box<Expr>, u64),
    Sum(Vec<Expr>),
    OfNat(Vec<NatStep>, Box<Expr>),
    /// At most [`DRAW`] limbs, and no step divides by 0.
    OfLimbs(Vec<NatStep>, Vec<Expr>),
}

#[derive(Clone, Copy, Debug)]
pub(super) enum NatStep {
    Div(u64),
    Mod(u64),
}

impl Expr {
    pub(super) fn eval<V: Value>(&self, c: &[V]) -> V {
        match self {
            Expr::Const(v) => V::from(*v),
            Expr::Form(f) => f.eval(c),
            Expr::Add(ab) => ab[0].eval(c) + ab[1].eval(c),
            Expr::Sub(ab) => ab[0].eval(c) - ab[1].eval(c),
            Expr::Mul(ab) => ab[0].eval(c) * ab[1].eval(c),
            Expr::Pow(base, k) => pow(&base.eval(c), *k),
            Expr::Sum(es) => es.iter().fold(V::zero(), |acc, e| acc + e.eval(c)),
            Expr::OfNat(steps, base) => V::of_nat(steps, base.eval(c)),
            Expr::OfLimbs(steps, limbs) => V::of_limbs(steps, &limbs.iter().map(|e| e.eval(c)).collect::<Vec<_>>()),
        }
    }

    fn arithmetic_without(&self, cols: &core::ops::Range<usize>) -> bool {
        match self {
            Expr::Const(_) => true,
            Expr::Form(f) => f.reads_none(cols),
            Expr::Add(ab) | Expr::Sub(ab) | Expr::Mul(ab) => ab.iter().all(|e| e.arithmetic_without(cols)),
            Expr::Pow(base, _) => base.arithmetic_without(cols),
            Expr::Sum(es) => es.iter().all(|e| e.arithmetic_without(cols)),
            Expr::OfNat(..) | Expr::OfLimbs(..) => false,
        }
    }
}

#[cfg(feature = "prover")]
impl Expr {
    pub(super) fn uses_dynamic(&self, columns: &[bool]) -> bool {
        match self {
            Self::Const(_) => false,
            Self::Form(f) => f.terms.iter().any(|(i, _)| columns[*i as usize]),
            Self::Add(v) | Self::Sub(v) | Self::Mul(v) => v.iter().any(|e| e.uses_dynamic(columns)),
            Self::Pow(e, _) | Self::OfNat(_, e) => e.uses_dynamic(columns),
            Self::Sum(v) | Self::OfLimbs(_, v) => v.iter().any(|e| e.uses_dynamic(columns)),
        }
    }
}

/// Reads one batch at a time; `start` is the current batch's first column.
pub(super) struct Parser<'b> {
    pub(super) r: Reader<'b>,
    pub(super) start: usize,
    pub(super) batch: usize,
}

impl Parser<'_> {
    fn bad(&self) -> PackageError {
        PackageError::Batch { batch: self.batch }
    }

    fn index(&mut self) -> Result<usize, PackageError> {
        usize::try_from(self.r.word()?.get()).map_err(|_| self.bad())
    }

    pub(super) fn form(&mut self) -> Result<Form, PackageError> {
        let constant = self.r.word()?;
        let mut terms = Vec::new();
        for _ in 0..self.index()? {
            let col = self.index()?;
            if col >= self.start {
                return Err(self.bad());
            }
            terms.push((col as u32, self.r.word()?));
        }
        Ok(Form { constant, terms })
    }

    fn pair(&mut self, depth: usize) -> Result<Box<[Expr; 2]>, PackageError> {
        Ok(Box::new([self.expr(depth + 1)?, self.expr(depth + 1)?]))
    }

    fn expr(&mut self, depth: usize) -> Result<Expr, PackageError> {
        if depth > MAX_DEPTH {
            return Err(self.bad());
        }
        Ok(match self.r.word()?.get() {
            0 => Expr::Const(self.r.word()?),
            1 => Expr::Form(self.form()?),
            2 => Expr::Add(self.pair(depth)?),
            3 => Expr::Sub(self.pair(depth)?),
            4 => Expr::Mul(self.pair(depth)?),
            5 => {
                let k = self.r.u64()?;
                Expr::Pow(Box::new(self.expr(depth + 1)?), k)
            }
            6 => {
                let mut es = Vec::new();
                for _ in 0..self.index()? {
                    es.push(self.expr(depth + 1)?);
                }
                Expr::Sum(es)
            }
            7 => {
                let steps = self.steps()?;
                Expr::OfNat(steps, Box::new(self.expr(depth + 1)?))
            }
            8 => {
                let n = self.index()?;
                let steps = self.steps()?;
                if n > DRAW || steps.iter().any(|s| matches!(s, NatStep::Div(0) | NatStep::Mod(0))) {
                    return Err(self.bad());
                }
                let mut limbs = Vec::with_capacity(n);
                for _ in 0..n {
                    limbs.push(self.expr(depth + 1)?);
                }
                Expr::OfLimbs(steps, limbs)
            }
            _ => return Err(self.bad()),
        })
    }

    fn steps(&mut self) -> Result<Vec<NatStep>, PackageError> {
        let mut steps = Vec::new();
        for _ in 0..self.index()? {
            steps.push(match (self.r.word()?.get(), self.r.u64()?) {
                (0, d) => NatStep::Div(d),
                (1, d) => NatStep::Mod(d),
                _ => return Err(self.bad()),
            });
        }
        Ok(steps)
    }
}
