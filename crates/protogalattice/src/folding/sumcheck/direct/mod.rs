//! DR-034 direct-assignment fresh sum-check (`DirectFresh.batchedFreshGame`).

#[cfg(feature = "prover")]
mod prover;

use pgl_arith::E;
#[cfg(feature = "prover")]
pub(crate) use prover::DirectFresh;

/// `Σ_{j < count} eq(point, j)` in `O(point.len())` multiplications.
pub(crate) fn prefix_eq_sum(point: &[E], count: usize) -> E {
    if count == 0 {
        return E::ZERO;
    }
    let n = point.len();
    if n < usize::BITS as usize && count >= (1usize << n) {
        return E::ONE;
    }
    let mut sum = E::ZERO;
    let mut prefix_weight = E::ONE;
    for bit in (0..n).rev() {
        let p = point[bit];
        if (count >> bit) & 1 == 1 {
            sum += prefix_weight * (E::ONE - p);
            prefix_weight *= p;
        } else {
            prefix_weight *= E::ONE - p;
        }
    }
    sum
}

/// Multilinear evaluation of the uncovered private `lane`-span indicator
/// `Σ_{[a, b)} Σ_{j ∈ [a, b)} eq(point, j)`.
pub(crate) fn is_lane_mle(lane_ranges: &[(usize, usize)], point: &[E]) -> E {
    lane_ranges
        .iter()
        .fold(E::ZERO, |acc, &(start, end)| acc + prefix_eq_sum(point, end) - prefix_eq_sum(point, start))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;
    use pgl_arith::Fq;

    #[test]
    fn is_lane_mle_matches_dense_sum() {
        let point: Vec<E> = (0..10).map(|i| E { re: Fq::reduce(17 + 5 * i), im: Fq::reduce(31 + 7 * i) }).collect();
        let ranges = [(5, 19), (64, 130), (300, 999)];
        let eq = crate::support::sumcheck::eq_table(&point, 1);
        let expected = ranges
            .iter()
            .flat_map(|&(a, b)| a..b)
            .fold(E::ZERO, |acc, idx| acc + eq[idx]);
        assert_eq!(is_lane_mle(&ranges, &point), expected);
    }
}
