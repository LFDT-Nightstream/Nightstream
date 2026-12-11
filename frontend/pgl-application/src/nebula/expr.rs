//! Lean `Circuit.Expr` and `Layout/R1CS.lean`.
//!
//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/nightstream/src/nebula/expr.rs`
//! (Apache-2.0; see `NOTICE`).
//! SPEC.md sections, Lean names and paths in this file are that repository's at that commit.

use std::{
    ops::{Add, Mul, Neg, Sub},
    rc::Rc,
};

use crate::FieldOps;
use crate::F;

use crate::application::{Affine, Variable};

/// `Circuit.Expr`: `sub` and `neg` are sugar, as in Lean.
#[derive(Clone, Debug)]
pub enum Expr {
    Var(Variable),
    Const(F),
    Add(Rc<Expr>, Rc<Expr>),
    Mul(Rc<Expr>, Rc<Expr>),
}

impl Expr {
    pub fn constant(value: u64) -> Self {
        Self::Const(F::from_u64(value))
    }
}

/// One row of an application (Lean `PortApp.rows`): an `Expr`, or the rank-one
/// row `[A, B, C]` of linear forms whose `Expr` is `affine C - affine A *
/// affine B`, with `affine` the left fold of `+ const c * e` from `const 0`.
/// A rank-one row keeps no `Expr` tree, and it lowers to the rows of its `Expr`.
#[derive(Clone, Debug)]
pub enum Row {
    Expr(Expr),
    RankOne([Vec<(Expr, F)>; 3]),
}

impl From<Expr> for Row {
    fn from(expression: Expr) -> Self {
        Self::Expr(expression)
    }
}

fn affine(form: &[(Expr, F)]) -> Expr {
    form.iter()
        .fold(Expr::constant(0), |sum, (word, coefficient)| {
            sum + Expr::Const(*coefficient) * word.clone()
        })
}

/// `lowerAffine` of `affine form`.
fn lower_form(form: &[(Expr, F)]) -> Option<Affine> {
    form.iter().try_fold(zero(), |sum, (word, coefficient)| {
        Some(sum + lower_affine(word)? * *coefficient)
    })
}

impl Row {
    /// The Lean `Expr` of the row.
    pub fn expr(&self) -> Expr {
        match self {
            Self::Expr(expression) => expression.clone(),
            Self::RankOne([a, b, c]) => affine(c) - affine(a) * affine(b),
        }
    }

    /// The one rank-one row that `live::circuit` emits for the row:
    /// `directConstraint` of an `Expr`, `rankOneConstraint` of a rank-one row.
    /// `None` when the row needs generated variables.
    pub(super) fn sides(&self) -> Option<Sides> {
        match self {
            Self::Expr(expression) => direct_row(expression),
            Self::RankOne(_) => self.rank_one(),
        }
    }

    /// `rankOneConstraint` of the row.
    pub(super) fn rank_one(&self) -> Option<Sides> {
        match self {
            Self::Expr(expression) => rank_one_row(expression),
            Self::RankOne(forms) => {
                let [a, b, c] = forms.each_ref().map(|form| lower_form(form));
                Some((a?, b?, c?))
            }
        }
    }
}

impl Add for Expr {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::Add(Rc::new(self), Rc::new(rhs))
    }
}

impl Mul for Expr {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::Mul(Rc::new(self), Rc::new(rhs))
    }
}

/// `Expr.neg e = const (-1) * e`.
impl Neg for Expr {
    type Output = Self;
    fn neg(self) -> Self {
        Self::Const(F::NEG_ONE) * self
    }
}

/// `Expr.sub a b = a + neg b`.
impl Sub for Expr {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        self + -rhs
    }
}

fn one() -> Affine {
    Affine::constant(F::ONE)
}

fn zero() -> Affine {
    Affine::constant(F::ZERO)
}

/// `lowerAffine`.
pub(super) fn lower_affine(expression: &Expr) -> Option<Affine> {
    match expression {
        Expr::Var(variable) => Some((*variable).into()),
        Expr::Const(value) => Some(Affine::constant(*value)),
        Expr::Add(left, right) => Some(lower_affine(left)? + lower_affine(right)?),
        Expr::Mul(left, right) => match (&**left, &**right) {
            (Expr::Const(value), right) => Some(lower_affine(right)? * *value),
            (left, Expr::Const(value)) => Some(lower_affine(left)? * *value),
            _ => None,
        },
    }
}

/// Lean `Row`: the sides `(A, B, C)` of `A · B = C`.
pub(super) type Sides = (Affine, Affine, Affine);

/// `directRecipeRow`.
fn recipe_row(output: Variable, recipe: &Expr) -> Option<Sides> {
    if let Some(lowered) = lower_affine(recipe) {
        return Some((lowered, one(), output.into()));
    }
    match recipe {
        Expr::Mul(left, right) => Some((lower_affine(left)?, lower_affine(right)?, output.into())),
        Expr::Add(product, rest) => match &**product {
            Expr::Mul(left, right) => Some((
                lower_affine(left)?,
                lower_affine(right)?,
                Affine::from(output) - lower_affine(rest)?,
            )),
            _ => None,
        },
        _ => None,
    }
}

fn affine_row(expression: &Expr) -> Option<Sides> {
    Some((lower_affine(expression)?, one(), zero()))
}

/// `rankOneConstraint`.
pub(super) fn rank_one_row(expression: &Expr) -> Option<Sides> {
    match expression {
        Expr::Add(constant, scaled) => match &**scaled {
            Expr::Mul(coefficient, product) => match (&**coefficient, &**product) {
                (Expr::Const(value), Expr::Mul(left, right)) if *value == F::NEG_ONE => {
                    Some((lower_affine(left)?, lower_affine(right)?, lower_affine(constant)?))
                }
                _ => None,
            },
            _ => None,
        },
        Expr::Mul(left, right) => Some((lower_affine(left)?, lower_affine(right)?, zero())),
        _ => None,
    }
}

/// `directConstraint`.
pub(super) fn direct_row(expression: &Expr) -> Option<Sides> {
    if let Expr::Add(output, scaled) = expression
        && let (Expr::Var(output), Expr::Mul(coefficient, recipe)) = (&**output, &**scaled)
        && let Expr::Const(value) = &**coefficient
    {
        if *value == F::NEG_ONE {
            return recipe_row(*output, recipe).or_else(|| affine_row(expression));
        }
        return affine_row(expression);
    }
    affine_row(expression).or_else(|| rank_one_row(expression))
}

#[cfg(test)]
#[path = "../../tests/nebula/rank_one.rs"]
mod tests;
