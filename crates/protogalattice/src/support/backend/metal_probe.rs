//! Blinded Ajtai commitments on Metal. Upload each masked witness beside its independent
//! mask, multiply both by the same public key, then subtract their ring products on the host.

use super::{Secret, SecretVec, Upload, Witness, with_dit};
use crate::folding::FixedTileSum;
use crate::support::commitment::{CommitKey, key_elements};
use crate::support::par::{on_large_stacks, run_without_stealing};
use alloc::{string::String, vec, vec::Vec};
use pgl_arith::{D, Rq, rq::evaluations::EvaluationProducts};
use pgl_metal::{Batch, MappedTile, TILE_RINGS};
use rayon::prelude::*;
use std::sync::{Mutex, PoisonError};
use zeroize::{Zeroize, Zeroizing};

const ROWS: usize = 17;
const PRODUCT_SLOTS: usize = 2 * (D - 1);
const MASK_GROUP: usize = 128;
const _: () = assert!(TILE_RINGS.is_multiple_of(MASK_GROUP));

/// The kernels of each batch size from one witness to five. A size opens on its first batch, and
/// again on the first batch after a failure.
pub(crate) struct MaskedCommitter([Mutex<Option<Batch>>; 5]);

/// The commitments, or `None` for a batch whose public shape the kernels do not serve.
type Commitments = Result<Option<Vec<SecretVec<Rq>>>, String>;

impl MaskedCommitter {
    /// Opens the kernels of one witness, so a host that cannot run them is an error here.
    pub(crate) fn open() -> Result<Self, String> {
        let single = Batch::new(1)?;
        let committer = Self(Default::default());
        *committer.0[0]
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(single);
        Ok(committer)
    }

    pub(super) fn commit(
        &self,
        key: &CommitKey,
        seeds: &[[u8; 32]],
        witnesses: &[&Witness],
    ) -> Commitments {
        let lengths: Vec<_> = witnesses.iter().map(|w| w.len()).collect();
        run_without_stealing(|| {
            with_dit(|| self.batch(key, seeds, &lengths, None, |w, i| witnesses[w][i]))
        })
    }

    pub(super) fn digits(
        &self,
        key: &CommitKey,
        seeds: &[[u8; 32]],
        digits: &[&[i8]],
        fixed: Option<&[&FixedTileSum]>,
    ) -> Commitments {
        let rings: Vec<_> = digits.iter().map(|w| w.as_chunks::<D>().0).collect();
        let lengths: Vec<_> = rings.iter().map(|w| w.len()).collect();
        let read = |w: usize, i: usize| Secret::<Rq>::from_signed(&rings[w][i]);
        run_without_stealing(|| with_dit(|| self.batch(key, seeds, &lengths, fixed, read)))
    }

    #[cfg(test)]
    pub(crate) fn lose_devices(&self) {
        for size in &self.0 {
            if let Some(batch) = size.lock().unwrap().as_ref() {
                batch.close();
            }
        }
    }

    fn batch(
        &self,
        key: &CommitKey,
        seeds: &[[u8; 32]],
        lengths: &[usize],
        fixed: Option<&[&FixedTileSum]>,
        read: impl Fn(usize, usize) -> Secret<Rq> + Sync,
    ) -> Commitments {
        let live = lengths.iter().copied().max().unwrap_or(0);
        let total = live.div_ceil(TILE_RINGS);
        let (Some(device), Some((words, blocks))) = (
            lengths.len().checked_sub(1).and_then(|i| self.0.get(i)),
            key.probe_key_words(),
        ) else {
            return Ok(None);
        };
        if key.kappa() != ROWS
            || seeds.len() != lengths.len()
            || live < TILE_RINGS
            || total > blocks / TILE_RINGS
        {
            return Ok(None);
        }
        let fixed = fixed.filter(|parts| {
            parts.len() == lengths.len()
                && parts.iter().all(|p| {
                    p.tiles == parts[0].tiles && p.rows.len() == ROWS && p.belongs_to(words)
                })
                && parts[0]
                    .tiles
                    .last()
                    .is_some_and(|last| lengths.iter().all(|len| *last < len / TILE_RINGS))
        });
        let tiles: Vec<_> = (0..total)
            .filter(|t| fixed.is_none_or(|p| p[0].tiles.binary_search(t).is_err()))
            .collect();
        let operands = 2 * lengths.len();
        let mut sums = Zeroizing::new(vec![0; ROWS * operands * PRODUCT_SLOTS]);
        if !tiles.is_empty() {
            let mut open = device.lock().unwrap_or_else(PoisonError::into_inner);
            let mut gpu = match open.take() {
                Some(gpu) => gpu,
                None => Batch::new(lengths.len())?,
            };
            let tile_words = TILE_RINGS * D;
            let mut staging = Zeroizing::new(vec![0; operands * tile_words]);
            let fill = |index: usize, output: &MappedTile| {
                let start = tiles[index] * TILE_RINGS;
                let write_public = || {
                    (0..ROWS).into_par_iter().for_each(|row| {
                        let from = (row * blocks + start) * D;
                        output.write(row * tile_words, &words[from..from + tile_words]);
                    });
                };
                let write_masked = || {
                    fill_masks(&mut staging, TILE_RINGS, start, lengths, seeds, &read);
                    staging
                        .par_chunks_exact_mut(tile_words)
                        .enumerate()
                        .for_each(|(i, part)| {
                            output.write((ROWS + i) * tile_words, part);
                            part.zeroize();
                        });
                };
                on_large_stacks(|| rayon::join(write_public, write_masked));
            };
            gpu.compute(tiles.len(), fill, |out| sums.copy_from_slice(out))?;
            *open = Some(gpu);
        }
        let value = |r: usize, op: usize| {
            let i = (r * operands + op) * PRODUCT_SLOTS;
            EvaluationProducts::from_reduced_slots(&sums[i..i + PRODUCT_SLOTS]).value()
        };
        Ok(Some(with_dit(|| {
            (0..lengths.len())
                .map(|w| {
                    (0..ROWS)
                        .map(|r| {
                            let delta = value(r, 2 * w) - value(r, 2 * w + 1);
                            Secret::new(fixed.map_or(delta, |p| delta + p[w].rows[r]))
                        })
                        .collect()
                })
                .collect()
        })))
    }
}

#[derive(Copy, Clone, Default)]
struct MaskPair([Rq; 2]);

impl zeroize::DefaultIsZeroes for MaskPair {}

fn fill_masks(
    staging: &mut [u64],
    tile: usize,
    start: usize,
    lengths: &[usize],
    seeds: &[[u8; 32]],
    read: &(impl Fn(usize, usize) -> Secret<Rq> + Sync),
) {
    let mut jobs = Vec::with_capacity(lengths.len() * (tile / MASK_GROUP));
    for (w, channels) in staging.chunks_exact_mut(2 * tile * D).enumerate() {
        let (masked, mask) = channels.split_at_mut(tile * D);
        let (masked, _) = masked.as_chunks_mut::<{ MASK_GROUP * D }>();
        let (mask, _) = mask.as_chunks_mut::<{ MASK_GROUP * D }>();
        let pairs = masked.iter_mut().zip(mask);
        for (i, (masked, mask)) in pairs.enumerate() {
            let first = start + i * MASK_GROUP;
            let count = lengths[w].saturating_sub(first).min(MASK_GROUP);
            if count > 0 {
                jobs.push((w, first, count, masked, mask));
            }
        }
    }
    jobs.into_par_iter().for_each_init(
        || {
            (
                Upload { witness: SecretVec::zeros(MASK_GROUP), live: MASK_GROUP },
                Zeroizing::new(MaskPair::default()),
            )
        },
        |(upload, random), (w, first, count, masked, mask)| {
            with_dit(|| {
                for i in (0..count).step_by(2) {
                    let col = first + i;
                    key_elements(&seeds[w], 0, [col as u64, (col + 1) as u64], &mut random.0);
                    for (j, &r) in random.0.iter().take(count - i).enumerate() {
                        upload.witness[i + j] = read(w, col + j) + r;
                        for (word, c) in mask[(i + j) * D..][..D].iter_mut().zip(r.coeffs()) {
                            *word = c.get();
                        }
                    }
                }
                upload.stage(&mut |i, ring| {
                    if i < count {
                        for (word, c) in masked[i * D..][..D].iter_mut().zip(ring.coeffs()) {
                            *word = c.get();
                        }
                    }
                });
            })
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use pgl_arith::Fq;

    #[test]
    fn masks_cancel_at_partial_groups_and_zero_padded_tails() {
        let tile = 2 * MASK_GROUP;
        let start = 3 * tile;
        let lengths = [start + MASK_GROUP + 1, start + 3, start];
        let seeds = [[17; 32], [43; 32], [59; 32]];
        let mut staging = Zeroizing::new(vec![0; lengths.len() * 2 * tile * D]);
        let ring = |w: usize, i: usize| {
            Rq::from_coeffs(core::array::from_fn(|j| {
                Fq::from_i64((i * j + w) as i64 - 359)
            }))
        };
        fill_masks(&mut staging, tile, start, &lengths, &seeds, &|w, i| {
            assert!(i < lengths[w]);
            Secret::new(ring(w, i))
        });
        for (w, channels) in staging.chunks_exact(2 * tile * D).enumerate() {
            let (masked, mask) = channels.split_at(tile * D);
            for i in 0..tile {
                let left = &masked[i * D..][..D];
                let right = &mask[i * D..][..D];
                if start + i < lengths[w] {
                    let mut expected = [Rq::ZERO];
                    key_elements(&seeds[w], 0, [(start + i) as u64], &mut expected);
                    for j in 0..D {
                        assert_eq!(right[j], expected[0].coeff(j).get());
                        assert_eq!(
                            Fq::reduce(left[j]) - Fq::reduce(right[j]),
                            ring(w, start + i).coeff(j)
                        );
                    }
                } else {
                    assert_eq!(left, &[0; D]);
                    assert_eq!(right, &[0; D]);
                }
            }
        }
    }
}
