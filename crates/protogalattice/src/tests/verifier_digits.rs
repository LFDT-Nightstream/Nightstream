use super::{D, E, Fq, verifier_digits};
use crate::folding::{Layout, Span};
use alloc::{vec, vec::Vec};

#[test]
fn digit_weights_only_need_the_occupied_block_prefix() {
    use super::equality;
    let point: Vec<_> = (0..5).map(|i| E { re: Fq::reduce(i + 2), im: Fq::reduce(19 - i) }).collect();
    let form: [E; D] = core::array::from_fn(|i| point[i % point.len()]);
    let full = equality(&point, 32);
    for (columns, expected) in [
        (Layout::from_spans(8, 32, 41, 1, &[]).unwrap(), 0),
        (Layout::from_spans(8, 32, 41, 1, &[Span::Lane]).unwrap(), 1),
        (Layout::from_spans(8, 32, 41, 1, &[Span::Field; 4]).unwrap(), 3),
        (Layout::new(32, &[vec![], vec![(16, 5), (1, 0)], vec![]]).unwrap(), 17),
        (Layout::new(32, &[vec![], vec![(31, 63)]]).unwrap(), 32),
    ] {
        let used = columns.elements_of(columns.columns());
        assert_eq!(used, expected);
        let short = crate::support::sumcheck::eq_prefix(&point, used, 1);
        assert_eq!(short, &full[..used]);
        assert_eq!(verifier_digits(&columns, &short, &form), verifier_digits(&columns, &full, &form));
    }
}

#[test]
fn verifier_column_weights_match_every_lane() {
    fn value(i: usize) -> E {
        E { re: Fq::from_i64((19 * i + 7) as i64), im: Fq::from_i64(-((11 * i + 3) as i64)) }
    }

    let mut shapes = Vec::new();
    for width in [0, 1, 41, D, D + 1] {
        let spans = (0..2 * D).map(|i| if i % 2 == 0 { Span::Lane } else { Span::Field }).collect::<Vec<_>>();
        shapes.push(Layout::from_spans(3 * D, 2 * D, width, 3, &spans).unwrap());
    }
    shapes.push(Layout::new(2, &[vec![], vec![(1, 62), (0, 3)], vec![(0, 7)], vec![]]).unwrap());

    let form = core::array::from_fn(value);
    for layout in shapes {
        let blocks: Vec<_> = (0..layout.m()).map(|i| value(i + D)).collect();
        let result = verifier_digits(&layout, &blocks, &form);
        for (column, actual) in result.into_iter().enumerate() {
            let expected = layout.span(column).enumerate().fold(E::ZERO, |sum, (i, (k, lane))| {
                sum + (blocks[k] * form[lane]).scale(Fq::reduce(3).pow(i as u64))
            });
            assert_eq!(actual, expected, "column {column}");
        }
    }
}

#[cfg(feature = "prover")]
#[test]
fn deferred_weights_equal_dense_half_chunk_folds() {
    use super::{Equality, Point, WeightTail, dot, equality, restore_tails};
    use crate::compress::sumcheck::WEIGHT_CHUNK;
    let value = |i| E { re: Fq::from_i64(i as i64 + 7), im: Fq::from_i64(-(i as i64) - 9) };
    let delta = value(3);
    let point: Vec<_> = (0..WEIGHT_CHUNK.ilog2() as usize - 1).map(value).collect();
    let folded: Vec<_> = (0..3 * WEIGHT_CHUNK).map(value).collect();
    let block_bits = (folded.len() / D).next_power_of_two().ilog2() as usize;
    let tail = WeightTail { claim: 0, offset: 2, first: 1, count: 2, mu: value(11), evaluation: core::array::from_fn(value),
        blocks: Equality::new(&(0..block_bits).map(|i| value(i + 19)).collect::<Vec<_>>()) };
    let half = WEIGHT_CHUNK / 2;
    let eq = equality(&point, half);
    let mut expected = vec![[E::ZERO; 2]; 8];
    for (i, entry) in expected[4..].iter_mut().enumerate() {
        let start = (2 * tail.first + i) * half;
        let mut weight = E::ZERO;
        for j in 0..half / D {
            let block = start / D + j;
            let projected = Point::new(delta).lanes(folded[block * D..(block + 1) * D].try_into().unwrap());
            let lanes: [E; D] = core::array::from_fn(|k| tail.mu * projected[k] + tail.evaluation[k] * tail.blocks.at(block));
            weight += dot(&eq[j * D..(j + 1) * D], &lanes);
        }
        entry[1] = weight;
    }
    let mut actual = vec![[E::ZERO; 2]; 8];
    let words: Vec<_> = folded.into_iter().map(crate::compress::key::coordinates).collect();
    restore_tails(&[tail], delta, &words, &point, &mut actual);
    assert_eq!(actual, expected);
}
