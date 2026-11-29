use neo_math::{D, K};

use super::{prefix, prefix_equality, KAPPA};
use crate::akita::requests::Word;
use crate::layout::LANE_VARS;

fn lanes(form: &[K; D], low: &[K]) -> Word {
    let mut sum = Word::ZERO;
    let mut h = 0;
    while h < D {
        let lane = Word::from_coordinate(form[h]);
        if h == 0 {
            sum = sum.add(lane.mul(prefix::equality_at(low, 0, 0)));
        } else {
            sum = sum.sub(lane.mul(prefix::equality_at(low, 0, D - h)));
        }
        h += 1;
    }
    sum
}

pub(super) fn value(form: &[K; D], beta: &[K], blocks: usize, point: &[K], omega: Word) -> Word {
    let (low, high) = point.split_at(LANE_VARS);
    let blocks = Word::from_coordinate(prefix_equality(beta, blocks, high));
    lanes(form, low).mul(omega.pow(KAPPA as u128)).mul(blocks)
}
