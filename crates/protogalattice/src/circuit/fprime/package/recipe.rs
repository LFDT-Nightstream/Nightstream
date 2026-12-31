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
use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use pgl_arith::ring::pow;
use pgl_arith::{DRAW, Fq, Q, U320};
use pgl_hash::poseidon2::{self, CONSTANT_COUNT, WIDTH};

use super::{BatchError, PackageError};
use crate::support::wire::Reader;

/// How deep an expression may nest. v1's program reaches 5 (measured, 2026-11-05). The bound
/// keeps the parser's recursion short on any input.
const MAX_DEPTH: usize = 32;

/// A trace's columns: one per S-box, one S-box per round constant.
const TRACE_COLUMNS: usize = CONSTANT_COUNT;

/// A witness program's batches, the first starting at column `start` and each where the last ended,
/// every value reading only the columns before its batch, and the column after the last batch.
pub(super) fn parse_program(witness: &[u8], start: usize) -> Result<(Vec<Recipe>, usize), PackageError> {
    let mut p = Parser { r: Reader::raw(witness), start, batch: 0, sharing: Sharing::default() };
    let mut recipes = Vec::new();
    while !p.r.is_empty() {
        p.batch = recipes.len();
        let found = p.index()?;
        if found != p.start {
            return Err(p.bad(BatchError::Start { found }));
        }
        let count = p.index()?;
        let recipe = match p.r.word()?.get() {
            0 => {
                let mut exprs = Vec::new();
                for _ in 0..count {
                    exprs.push(p.expr(0)?);
                }
                Recipe::Exprs(exprs, core::mem::take(&mut p.sharing).sizes())
            }
            1 => {
                if count != TRACE_COLUMNS {
                    return Err(p.bad(BatchError::TraceColumns { columns: count }));
                }
                let forms = p.index()?;
                if forms != WIDTH {
                    return Err(p.bad(BatchError::TraceForms { forms }));
                }
                let forms = (0..WIDTH).map(|_| p.form()).collect::<Result<Vec<_>, _>>()?;
                Recipe::Trace(Box::new(forms.try_into().expect("16 forms")))
            }
            tag => return Err(p.bad(BatchError::RecipeTag { tag })),
        };
        p.start = p.start.checked_add(count).ok_or(p.bad(BatchError::Index))?;
        recipes.push(recipe);
    }
    Ok((recipes, p.start))
}

/// One batch's values.
#[derive(Clone, Debug)]
pub(super) enum Recipe {
    Exprs(Vec<Expr>, Slots),
    Trace(Box<[Form; WIDTH]>),
}

impl Recipe {
    /// Write the batch's values into the circuit's columns `c` from column `at`, every column
    /// before it filled, and return the column after them.
    pub(super) fn run(&self, c: &mut [Fq], mut at: usize) -> usize {
        match self {
            Recipe::Exprs(exprs, slots) => {
                let mut scratch = slots.scratch();
                for e in exprs {
                    let v = e.eval(c, &mut scratch);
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
}

const MAX_SLOTS: usize = 1 << 16;

#[derive(Default)]
struct Sharing<'a> {
    forms: BTreeMap<&'a [u8], u16>,
    draws: BTreeMap<&'a [u8], usize>,
    prefixes: BTreeMap<(usize, NatStep), u16>,
}

impl<'a> Sharing<'a> {
    fn sizes(&self) -> Slots {
        Slots { forms: self.forms.len(), prefixes: self.prefixes.len() }
    }

    fn form(&mut self, encoded: &'a [u8]) -> Option<u16> {
        if self.forms.len() + self.prefixes.len() >= MAX_SLOTS {
            return None;
        }
        let next = self.forms.len() as u16;
        Some(*self.forms.entry(encoded).or_insert(next))
    }

    fn prefixes(&mut self, limbs: &'a [u8], steps: &[NatStep]) -> Vec<u16> {
        if steps.is_empty() || self.forms.len() + self.prefixes.len() >= MAX_SLOTS {
            return Vec::new();
        }
        let next = MAX_SLOTS + self.draws.len();
        let mut parent = *self.draws.entry(limbs).or_insert(next);
        let mut slots = Vec::new();
        for &step in steps {
            if self.forms.len() + self.prefixes.len() >= MAX_SLOTS {
                break;
            }
            let next = self.prefixes.len() as u16;
            let slot = *self.prefixes.entry((parent, step)).or_insert(next);
            slots.push(slot);
            parent = usize::from(slot);
        }
        slots
    }
}

#[derive(Clone, Debug)]
pub(super) struct Slots {
    forms: usize,
    prefixes: usize,
}

impl Slots {
    fn scratch(&self) -> Scratch {
        Scratch { forms: vec![None; self.forms], prefixes: vec![None; self.prefixes] }
    }
}

#[derive(Default)]
pub(super) struct Scratch {
    forms: Vec<Option<Fq>>,
    prefixes: Vec<Option<U320>>,
}

/// `c + Σ a_i · z_{col_i}` over the columns before its batch.
#[derive(Clone, Debug)]
pub(super) struct Form {
    constant: Fq,
    pub(super) terms: Vec<(u32, Fq)>,
}

impl Form {
    fn eval(&self, c: &[Fq]) -> Fq {
        self.terms.iter().fold(self.constant, |acc, &(col, a)| {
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
}

#[derive(Clone, Debug)]
pub(super) enum Expr {
    Const(Fq),
    Form(Form, Option<u16>),
    Add(Box<[Expr; 2]>),
    Sub(Box<[Expr; 2]>),
    Mul(Box<[Expr; 2]>),
    Pow(Box<Expr>, u64),
    Sum(Vec<Expr>),
    OfNat(Vec<NatStep>, Box<Expr>),
    /// At most [`DRAW`] limbs, and no step divides by 0.
    OfLimbs(Vec<NatStep>, Vec<Expr>, Vec<u16>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum NatStep {
    Div(u64),
    Mod(u64),
}

impl Expr {
    pub(super) fn eval(&self, c: &[Fq], scratch: &mut Scratch) -> Fq {
        match self {
            Expr::Const(v) => *v,
            Expr::Form(f, slot) => match slot.and_then(|slot| scratch.forms.get_mut(usize::from(slot))) {
                Some(value) => *value.get_or_insert_with(|| f.eval(c)),
                None => f.eval(c),
            },
            Expr::Add(ab) => ab[0].eval(c, scratch) + ab[1].eval(c, scratch),
            Expr::Sub(ab) => ab[0].eval(c, scratch) - ab[1].eval(c, scratch),
            Expr::Mul(ab) => ab[0].eval(c, scratch) * ab[1].eval(c, scratch),
            Expr::Pow(base, k) => pow(&base.eval(c, scratch), *k),
            Expr::Sum(es) => es.iter().fold(Fq::ZERO, |acc, e| acc + e.eval(c, scratch)),
            Expr::OfNat(steps, base) => of_nat(steps, base.eval(c, scratch)),
            Expr::OfLimbs(steps, limbs, slots) => of_limbs(steps, limbs, slots, c, scratch),
        }
    }
}

#[cfg(feature = "prover")]
impl Expr {
    pub(super) fn uses_dynamic(&self, columns: &[bool]) -> bool {
        match self {
            Self::Const(_) => false,
            Self::Form(f, _) => f.terms.iter().any(|(i, _)| columns[*i as usize]),
            Self::Add(v) | Self::Sub(v) | Self::Mul(v) => v.iter().any(|e| e.uses_dynamic(columns)),
            Self::Pow(e, _) | Self::OfNat(_, e) => e.uses_dynamic(columns),
            Self::Sum(v) | Self::OfLimbs(_, v, _) => v.iter().any(|e| e.uses_dynamic(columns)),
        }
    }
}

/// `Expr.ofNat`: `Fin.ofNat` of the base's natural number after `steps`.
fn of_nat(steps: &[NatStep], base: Fq) -> Fq {
    Fq::reduce(steps.iter().fold(base.get(), |v, s| match *s {
        NatStep::Div(d) => v.checked_div(d).unwrap_or(0),
        NatStep::Mod(d) => v.checked_rem(d).unwrap_or(v),
    }))
}

/// `Expr.ofLimbs`: the same of the natural number whose base-q digits are `limbs`.
fn of_limbs(steps: &[NatStep], limbs: &[Expr], slots: &[u16], c: &[Fq], scratch: &mut Scratch) -> Fq {
    let cached = slots.iter().enumerate().rev().find_map(|(i, &slot)| {
        let n = (*scratch.prefixes.get(usize::from(slot))?)?;
        Some((i + 1, n))
    });
    let (start, mut n) = cached.unwrap_or_else(|| {
        let mut draw = [Fq::ZERO; DRAW];
        for (out, limb) in draw.iter_mut().zip(limbs) {
            *out = limb.eval(c, scratch);
        }
        (0, U320::from_limbs(&draw))
    });
    for (i, step) in steps.iter().enumerate().skip(start) {
        match *step {
            NatStep::Div(d) => _ = n.div_rem(d),
            NatStep::Mod(d) => n = U320::from_u64(n.div_rem(d)),
        }
        if let Some(value) = slots.get(i).and_then(|&slot| scratch.prefixes.get_mut(usize::from(slot))) {
            *value = Some(n);
        }
    }
    Fq::reduce(n.div_rem(Q))
}

/// Reads one batch at a time; `start` is the current batch's first column.
struct Parser<'b> {
    r: Reader<'b>,
    sharing: Sharing<'b>,
    start: usize,
    batch: usize,
}

impl Parser<'_> {
    fn bad(&self, rule: BatchError) -> PackageError {
        PackageError::Batch { batch: self.batch, start: self.start, rule }
    }

    fn index(&mut self) -> Result<usize, PackageError> {
        usize::try_from(self.r.word()?.get()).map_err(|_| self.bad(BatchError::Index))
    }

    fn form(&mut self) -> Result<Form, PackageError> {
        let constant = self.r.word()?;
        let mut terms = Vec::new();
        for _ in 0..self.index()? {
            let col = self.index()?;
            if col >= self.start {
                return Err(self.bad(BatchError::Reads { column: col }));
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
            return Err(self.bad(BatchError::Depth));
        }
        Ok(match self.r.word()?.get() {
            0 => Expr::Const(self.r.word()?),
            1 => {
                let begin = self.r.remaining();
                let form = self.form()?;
                let slot = self.sharing.form(&begin[..begin.len() - self.r.remaining().len()]);
                Expr::Form(form, slot)
            }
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
                if n > DRAW {
                    return Err(self.bad(BatchError::Limbs { limbs: n }));
                }
                if steps.iter().any(|s| matches!(s, NatStep::Div(0) | NatStep::Mod(0))) {
                    return Err(self.bad(BatchError::ZeroStep));
                }
                let begin = self.r.remaining();
                let mut limbs = Vec::with_capacity(n);
                for _ in 0..n {
                    limbs.push(self.expr(depth + 1)?);
                }
                let slots = self.sharing.prefixes(&begin[..begin.len() - self.r.remaining().len()], &steps);
                Expr::OfLimbs(steps, limbs, slots)
            }
            tag => return Err(self.bad(BatchError::ExprTag { tag })),
        })
    }

    fn steps(&mut self) -> Result<Vec<NatStep>, PackageError> {
        let mut steps = Vec::new();
        for _ in 0..self.index()? {
            steps.push(match (self.r.word()?.get(), self.r.u64()?) {
                (0, d) => NatStep::Div(d),
                (1, d) => NatStep::Mod(d),
                (kind, _) => return Err(self.bad(BatchError::StepKind { kind })),
            });
        }
        Ok(steps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn program(words: Vec<u64>) -> (Vec<Recipe>, usize) {
        let bytes = words.into_iter().flat_map(u64::to_le_bytes).collect::<Vec<_>>();
        parse_program(&bytes, 1).unwrap()
    }

    #[test]
    fn repeated_forms_depend_on_the_full_form_and_current_assignment() {
        let mut words = vec![1, 5, 0];
        for (constant, coefficient) in [(3, 5), (3, 5), (4, 5), (3, 6), (3, 5)] {
            words.extend([1, constant, 1, 0, coefficient]);
        }
        words.extend([6, 1, 0, 1, 3, 1, 1, 5]);
        let (recipes, columns) = program(words);
        assert!(matches!(recipes[0], Recipe::Exprs(_, Slots { forms: 3, prefixes: 0 })));
        for x in [7, 0, 41] {
            let mut c = vec![Fq::ZERO; columns];
            c[0] = Fq::reduce(x);
            recipes.iter().fold(1, |at, recipe| recipe.run(&mut c, at));
            let y = 3 + 5 * x;
            assert_eq!(c, [x, y, y, y + 1, y + x, y, 3 + 5 * y].map(Fq::reduce));
        }
    }

    #[test]
    fn wide_prefixes_keep_the_unreduced_integer_and_distinguish_limbs_and_steps() {
        let mut words = vec![1, 5, 0];
        for (high, kind, divisor) in [(9, 1, 17), (9, 0, 17), (9, 1, 19), (8, 1, 17), (9, 1, 17)] {
            words.extend([8, 2, 2, 0, 3, kind, divisor, 1, 2, 1, 0, 5, 0, high]);
        }
        let (recipes, columns) = program(words);
        assert!(matches!(recipes[0], Recipe::Exprs(_, Slots { forms: 1, prefixes: 6 })));
        for x in [1, 17, 39] {
            let mut c = vec![Fq::ZERO; columns];
            c[0] = Fq::reduce(x);
            recipes[0].run(&mut c, 1);
            let n = |high: u128| (high * u128::from(Q) + u128::from(2 + 5 * x)) / 3;
            let expected = [n(9) % 17, n(9) / 17, n(9) % 19, n(8) % 17, n(9) % 17];
            assert_eq!(c[1..], expected.map(|v| Fq::reduce(v as u64)));
        }
    }

    #[test]
    fn a_batch_can_outgrow_the_scratch_budget_mid_expression() {
        let mut words = vec![1, MAX_SLOTS as u64 + 1, 0];
        for constant in 0..MAX_SLOTS as u64 - 1 {
            words.extend([1, constant, 0]);
        }
        words.extend([8, 1, 2, 0, 3, 1, 17, 0, 200]);
        words.extend([1, 4, 1, 0, 3]);
        let (recipes, columns) = program(words);
        let mut c = vec![Fq::ZERO; columns];
        c[0] = Fq::reduce(9);
        assert_eq!(recipes[0].run(&mut c, 1), columns);
        assert_eq!(c[MAX_SLOTS..], [Fq::reduce(15), Fq::reduce(31)]);
    }
}
