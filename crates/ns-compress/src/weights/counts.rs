use std::ops::Add;

use neo_math::{field::Q, F, K};

use super::Challenges;
use crate::akita::requests::Word;
use crate::layout::{CellSlice, LOOKUPS};
use crate::Error;

pub(super) fn equalities(point: &[K], bits: usize, count: usize, value: Word, out: &mut Vec<Word>) {
    if out.len() >= count {
        return;
    }
    if bits == 0 {
        out.push(value);
        return;
    }
    let high = value.mul(Word::from_coordinate(point[bits - 1]));
    equalities(point, bits - 1, count, value.sub(high), out);
    equalities(point, bits - 1, count, high, out);
}

struct Fraction {
    real: F,
    imaginary: F,
    denominator: F,
}

impl Fraction {
    fn add(self, weight: Word, denominator: F) -> Self {
        Self {
            real: self.real * denominator + F::new(weight.c0) * self.denominator,
            imaginary: self.imaginary * denominator + F::new(weight.c1) * self.denominator,
            denominator: self.denominator * denominator,
        }
    }

    fn value(self) -> Result<Word, Error> {
        let denominator = Word::from_coordinate(K::new([self.denominator, F::new(0)]));
        if denominator.c0 == 0 {
            return Err(Error::Challenge);
        }
        let inverse = F::new(denominator.pow(Q as u128 - 2).c0);
        Ok(Word::from_coordinate(K::new([
            self.real * inverse,
            self.imaginary * inverse,
        ])))
    }
}

fn lookup(weights: &[Word], start: F) -> Result<Word, Error> {
    let mut sum = Fraction {
        real: F::new(0),
        imaginary: F::new(0),
        denominator: F::new(1),
    };
    let mut denominator = start;
    let mut i = 0;
    while i < weights.len() {
        sum = sum.add(weights[i], denominator);
        denominator = denominator.add(F::new(Q - 1));
        i += 1;
    }
    sum.value()
}

pub(super) fn evaluate(counts: CellSlice, bound: u64, lambda: K, ch: &Challenges, rho: &[K]) -> Result<K, Error> {
    if bound > u64::from(u16::MAX) / 2 {
        return Err(Error::Layout("a table exceeds the code width"));
    }
    let count = 2 * bound as usize + 1;
    let point = &rho[..counts.vars];
    let mut weights = Vec::with_capacity(count);
    equalities(point, point.len(), count, Word::ONE, &mut weights);
    assert!(weights.len() == count);
    let mut value = Word::ZERO;
    let mut k = 0;
    while k < LOOKUPS {
        let start = ch.taus[k].add_wide(F::new(bound));
        let sum = lookup(&weights, start)?;
        value = value.add(Word::from_coordinate(ch.psi[k]).mul(sum));
        k += 1;
    }
    let scale = Word::from_coordinate(counts.selector(rho)).mul(Word::from_coordinate(lambda));
    Ok(Word::ZERO.sub(scale.mul(value)).coordinate())
}
