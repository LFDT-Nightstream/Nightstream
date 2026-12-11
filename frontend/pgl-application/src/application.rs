//! The affine forms of an application's rows over its variables.
//!
//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/nightstream/src/application/mod.rs`
//! (Apache-2.0; see `NOTICE`), without the builder that wrote the old prover's step packages
//! (`builder.rs`, `expression.rs`, `poseidon2.rs`). `Affine` no longer carries that builder's
//! expression tree, so two forms are equal when their constants and terms are.

use std::ops::{Add, Mul, Sub};

use crate::Fq;

/// An application-local variable. A prover assigns its column.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Variable(pub(super) usize);

pub(crate) fn private_variables(count: usize) -> Vec<Variable> {
    (4..4 + count).map(Variable).collect()
}

impl Variable {
    pub fn index(self) -> usize {
        self.0
    }
}

/// A canonical affine field expression with ordered, nonzero coefficients.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Affine {
    constant: Fq,
    terms: Vec<(Variable, Fq)>,
}

impl Affine {
    pub fn constant(value: Fq) -> Self {
        Self {
            constant: value,
            terms: Vec::new(),
        }
    }

    pub fn variable(variable: Variable) -> Self {
        Self {
            constant: Fq::ZERO,
            terms: vec![(variable, Fq::ONE)],
        }
    }

    pub fn constant_term(&self) -> Fq {
        self.constant
    }

    pub fn terms(&self) -> &[(Variable, Fq)] {
        &self.terms
    }
}

impl From<Variable> for Affine {
    fn from(value: Variable) -> Self {
        Self::variable(value)
    }
}

impl From<Fq> for Affine {
    fn from(value: Fq) -> Self {
        Self::constant(value)
    }
}

impl Add for Affine {
    type Output = Self;

    fn add(mut self, rhs: Self) -> Self {
        self.constant += rhs.constant;
        let mut merged = Vec::with_capacity(self.terms.len() + rhs.terms.len());
        let mut left = self.terms.into_iter().peekable();
        let mut right = rhs.terms.into_iter().peekable();
        while let (Some(&(a, _)), Some(&(b, _))) = (left.peek(), right.peek()) {
            match a.cmp(&b) {
                std::cmp::Ordering::Less => merged.push(left.next().unwrap()),
                std::cmp::Ordering::Greater => merged.push(right.next().unwrap()),
                std::cmp::Ordering::Equal => {
                    let (_, coefficient) = left.next().unwrap();
                    let coefficient = coefficient + right.next().unwrap().1;
                    if coefficient != Fq::ZERO {
                        merged.push((a, coefficient));
                    }
                }
            }
        }
        merged.extend(left);
        merged.extend(right);
        self.terms = merged;
        self
    }
}

impl Sub for Affine {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        self + rhs * -Fq::ONE
    }
}

impl Mul<Fq> for Affine {
    type Output = Self;

    fn mul(mut self, rhs: Fq) -> Self {
        self.constant *= rhs;
        for (_, coefficient) in &mut self.terms {
            *coefficient *= rhs;
        }
        self.terms
            .retain(|(_, coefficient)| *coefficient != Fq::ZERO);
        self
    }
}
