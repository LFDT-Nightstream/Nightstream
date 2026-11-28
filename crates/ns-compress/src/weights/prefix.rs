use neo_math::{D, F, K};

use crate::akita::requests::Word;

const ZERO: Word = Word { c0: 0, c1: 0 };
const ONE: Word = Word { c0: 1, c1: 0 };

pub(super) fn high(at: &[K], mut bit: usize) -> Word {
    let mut value = ONE;
    while bit < at.len() {
        value = value.mul(Word::from_coordinate(at[bit]).one_minus());
        bit += 1;
    }
    value
}

pub(super) fn weight(point: &[K], at: &[K], bit: usize, count: usize) -> (Word, Word) {
    if bit == point.len() {
        let high = high(at, bit);
        return if count == 0 { (ZERO, high) } else { (high, ZERO) };
    }
    let p = Word::from_coordinate(point[bit]);
    let a = Word::from_coordinate(at[bit]);
    let zero = p.one_minus().mul(a.one_minus());
    let one = p.mul(a);
    let (below, equal) = weight(point, at, bit + 1, count / 2);
    let sum = zero.add(one).mul(below);
    if count % 2 == 1 {
        (sum.add(zero.mul(equal)), one.mul(equal))
    } else {
        (sum, zero.mul(equal))
    }
}

pub(crate) fn equality_at(point: &[K], bit: usize, index: usize) -> Word {
    if bit == point.len() {
        return ONE;
    }
    let x = Word::from_coordinate(point[bit]);
    let factor = if index % 2 == 1 { x } else { x.one_minus() };
    factor.mul(equality_at(point, bit + 1, index / 2))
}

pub(super) fn lane_form(delta: K, point: &[K]) -> [K; D] {
    let delta = Word::from_coordinate(delta);
    let mut coefficients = [Word::ZERO; D];
    let mut value = Word::ZERO;
    let mut power = Word::ONE;
    let mut lane = 0;
    while lane < D {
        let x = equality_at(point, 0, lane);
        coefficients[lane] = x;
        value = value.add(x.mul(power));
        power = power.mul(delta);
        lane += 1;
    }
    let wrap = Word::ONE.add(power);
    let mut form = [K::new([F::new(0); 2]); D];
    let mut lane = 0;
    while lane < D {
        form[lane] = value.coordinate();
        value = value.mul(delta).sub(wrap.mul(coefficients[D - 1 - lane]));
        lane += 1;
    }
    form
}
