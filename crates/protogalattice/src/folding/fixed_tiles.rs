use super::LaneSetup;
use crate::support::backend::SecretVec;
use alloc::{vec, vec::Vec};
use pgl_arith::rq::evaluations::{EvaluationProducts, Evaluations};
use pgl_arith::{D, Fq, Rq};
use rayon::prelude::*;
use std::eprintln;
use std::sync::{Arc, Weak};

pub(crate) const RINGS: usize = 4096;
pub(crate) struct FixedTileSum {
    pub(crate) tiles: Vec<usize>,
    pub(crate) rows: Vec<Rq>,
    words: Weak<Vec<u64>>,
}
impl core::fmt::Debug for FixedTileSum {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FixedTileSum").field("tiles", &self.tiles).finish()
    }
}
impl FixedTileSum {
    pub(crate) fn belongs_to(&self, words: &Arc<Vec<u64>>) -> bool {
        self.words.ptr_eq(&Arc::downgrade(words))
    }
    pub(crate) fn build(setup: &LaneSetup, template: &[Fq], varying: &[bool]) -> Option<Self> {
        let key = setup.key();
        let (words, blocks) = key.probe_key_words()?;
        let offsets = setup.layout().packed_offsets()?.get(..=template.len())?;
        let kappa = key.kappa();
        if varying.len() != template.len() || kappa == 0 || words.len() != kappa * blocks * D {
            return None;
        }
        let digits = *offsets.last()? as usize;
        let tiles = fixed_tiles(offsets, varying, D * RINGS);
        if tiles.is_empty() {
            return None;
        }
        let z = SecretVec::new(template.to_vec());
        let mut encoded = vec![0i8; digits.next_multiple_of(D)];
        crate::folding::claims::prover::encode_signed(offsets, setup.layout().radix(), &z, &mut encoded, crate::support::par::threads());
        let prepared = key.prepared()?;
        let cached = prepared.len() / kappa;
        const STRIDE: usize = 256;
        let rows = (0..tiles.len() * RINGS / STRIDE)
            .into_par_iter()
            .map(|part| {
                let start = tiles[part / (RINGS / STRIDE)] * RINGS + (part % (RINGS / STRIDE)) * STRIDE;
                let mut sum = vec![EvaluationProducts::ZERO; kappa];
                let mut digit = Evaluations::ZERO;
                let mut uncached = Evaluations::ZERO;
                for col in start..start + STRIDE {
                    let raw = &encoded[col * D..][..D];
                    Rq::from_coeffs(core::array::from_fn(|j| Fq::from_i64(i64::from(raw[j])))).evaluations(&mut digit);
                    for (row, acc) in sum.iter_mut().enumerate() {
                        let factor = if col < cached {
                            &prepared[col * kappa + row]
                        } else {
                            let at = (row * blocks + col) * D;
                            Rq::from_coeffs(core::array::from_fn(|j| Fq::reduce(words[at + j]))).evaluations(&mut uncached);
                            &uncached
                        };
                        acc.add(factor, &digit);
                    }
                }
                sum.into_iter().map(|a| a.value()).collect::<Vec<_>>()
            })
            .reduce_with(|mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += y;
                }
                a
            })?;
        eprintln!("FIXED_TILE_SETUP tiles={} key_rows={}", tiles.len(), rows.len());
        Some(Self { tiles, rows, words: Arc::downgrade(words) })
    }
}

fn fixed_tiles(offsets: &[u32], varying: &[bool], tile_width: usize) -> Vec<usize> {
    let digits = *offsets.last().expect("layout includes constant column") as usize;
    let mut fixed = vec![true; digits / (tile_width)];
    for (&v, span) in varying.iter().zip(offsets.windows(2)) {
        let (from, to) = (span[0] as usize, span[1] as usize);
        if v && from < to {
            let end = to.div_ceil(tile_width).min(fixed.len());
            if from / (tile_width) < end {
                fixed[from / (tile_width)..end].fill(false);
            }
        }
    }
    fixed.iter().enumerate().filter_map(|(i, &ok)| ok.then_some(i)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fixed_tiles_match_scalar_digit_ownership() {
        let offsets = [0, 0, 7, 17, 31, 32, 52, 52, 57];
        for mask in 0..(1 << 8) {
            let varying = (0..8).map(|i| mask & (1 << i) != 0).collect::<Vec<_>>();
            for size in [1, 2, 4, 7, 8, 15, 16, 31, 64] {
                let expected = (0..57 / size)
                    .filter(|tile| {
                        (tile * size..(tile + 1) * size).all(|i| {
                            let col = offsets.partition_point(|&x| x as usize <= i) - 1;
                            !varying[col]
                        })
                    })
                    .collect::<Vec<_>>();
                assert_eq!(fixed_tiles(&offsets, &varying, size), expected);
            }
        }
    }
}
