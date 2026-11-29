use neo_math::K;

use crate::akita::requests::Word;

fn prefix(point: &[K], index: usize, count: usize, gamma: Word) -> (Word, Word) {
    if index == point.len() {
        let zero = Word { c0: 0, c1: 0 };
        let one = Word { c0: 1, c1: 0 };
        return match count {
            0 => (zero, one),
            1 => (one, gamma),
            _ => unreachable!(),
        };
    }
    let x = Word::from_coordinate(point[index]);
    let zero = x.one_minus();
    let one = x.mul(gamma);
    let (below, next) = prefix(point, index + 1, count / 2, gamma.mul(gamma));
    let pairs = zero.add(one).mul(below);
    if count % 2 == 1 {
        (pairs.add(zero.mul(next)), one.mul(next))
    } else {
        (pairs, zero.mul(next))
    }
}

pub(super) fn weight(point: &[K], count: usize, gamma: K) -> K {
    prefix(point, 0, count, Word::from_coordinate(gamma))
        .0
        .coordinate()
}
