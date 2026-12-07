use alloc::vec::Vec;
use pgl_arith::E;

pub(crate) fn full_round(alpha: E, constant: E, tail: &[E]) -> Vec<E> {
    let intercept = E::ONE - alpha;
    let slope = alpha - intercept;
    let mut full = Vec::with_capacity(tail.len() + 2);
    full.push(intercept * constant);
    let mut previous = constant;
    for &next in tail {
        full.push(slope * previous + intercept * next);
        previous = next;
    }
    full.push(slope * previous);
    full
}

/// `Compression.Lib.factoredRound_restore` recovers the quotient constant from the Boolean sum.
pub(crate) fn unpack(tail: &[E], alpha: E, claim: E) -> Vec<E> {
    let tail_sum = tail.iter().fold(E::ZERO, |sum, &coeff| sum + coeff);
    full_round(alpha, claim - alpha * tail_sum, tail)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::support::sumcheck::eval;
    use pgl_arith::Fq;

    #[test]
    fn recovers_full_round_at_degenerate_challenges_and_zero_prefix() {
        let u = E { re: Fq::ZERO, im: Fq::ONE };
        let half = E::from_base(Fq::reduce(2).inv());
        for alpha in [E::ZERO, E::ONE, half, u, E::ONE + u] {
            for scale in [E::ZERO, E::ONE, u] {
                for len in 1..=8 {
                    let quotient: Vec<_> = (0..len).map(|i| scale * (u + E::from_base(Fq::reduce(i + 1)))).collect();
                    let value = |x| ((E::ONE - alpha) * (E::ONE - x) + alpha * x) * eval(&quotient, x);
                    let restored = unpack(&quotient[1..], alpha, value(E::ZERO) + value(E::ONE));
                    assert_eq!(restored.len(), quotient.len() + 1);
                    for x in 0..=len {
                        let x = u + E::from_base(Fq::reduce(x));
                        assert_eq!(eval(&restored, x), value(x));
                    }
                }
            }
        }
    }
}
