use neo_math::{D, F, K};

use super::KAPPA;
use crate::akita::requests::Word;
use crate::{CeClaim, Statement};

#[derive(Clone, Copy)]
enum Source {
    Commitment(usize),
    Public(usize),
}

fn address(source: Source, index: usize) -> usize {
    match source {
        Source::Commitment(row) => row * D + index,
        Source::Public(columns) => {
            let Some(offset) = (index % D).checked_mul(columns) else {
                unreachable!()
            };
            let Some(cell) = offset.checked_add(index / D) else {
                unreachable!()
            };
            cell
        }
    }
}

fn base_value(data: &[F], source: Source, mut count: usize, x: Word) -> Word {
    let mut value = Word { c0: 0, c1: 0 };
    while count > 0 {
        count -= 1;
        let base = data[address(source, count)];
        let coefficient = Word::from_coordinate(K::new([base, F::new(0)]));
        value = value.mul(x).add(coefficient);
    }
    value
}

fn extension_value(data: &[K], x: Word) -> Word {
    let mut count = D;
    let mut value = Word { c0: 0, c1: 0 };
    while count > 0 {
        count -= 1;
        value = value.mul(x).add(Word::from_coordinate(data[count]));
    }
    value
}

fn equation(ce: &CeClaim, index: usize, delta: Word) -> Word {
    if index < KAPPA {
        base_value(ce.c.data(), Source::Commitment(index), D, delta)
    } else if index == KAPPA {
        extension_value(&ce.eval_k, delta)
    } else {
        extension_value(&ce.eval_a[index - KAPPA - 1], delta)
    }
}

fn batch(ce: &CeClaim, omega: Word, delta: Word, mut value: Word) -> Word {
    let Some(mut count) = ce.eval_a.len().checked_add(KAPPA + 1) else {
        unreachable!()
    };
    while count > 0 {
        count -= 1;
        value = value.mul(omega).add(equation(ce, count, delta));
    }
    value
}

pub(crate) fn claim(statement: &Statement<'_>, omega: Word, delta: Word, gamma: Word) -> Word {
    let ce = statement.claim();
    let cells = ce.X.to_dense_vec();
    let public = base_value(&cells, Source::Public(ce.X.cols()), ce.m_in, gamma);
    batch(ce, omega, delta, public)
}
