//! Tiles of masked commitments on Metal.

use super::{ROWS, TILE_RINGS};
use crate::compress::Engine;
use crate::support::par::on_large_stacks;
use alloc::{string::String, sync::Arc, vec::Vec};
use pgl_arith::D;
use pgl_metal::{Batch, MappedTile};
use rayon::prelude::*;
use std::sync::{Mutex, PoisonError};
use zeroize::Zeroize;

const _: () = assert!(TILE_RINGS == pgl_metal::TILE_RINGS);

/// The kernels of each batch size from one witness to five. A size opens on its first batch, and
/// again on the first batch after a failure.
pub(crate) struct Device([Mutex<Option<Batch>>; 5]);

impl Device {
    pub(super) const ENGINE: Engine = Engine::Metal;

    /// Opens the kernels of one witness, so a host that cannot run them is an error here.
    pub(super) fn open() -> Result<Self, String> {
        let single = Batch::new(1)?;
        let device = Self(Default::default());
        *device.0[0].lock().unwrap_or_else(PoisonError::into_inner) = Some(single);
        Ok(device)
    }

    pub(super) fn is_default() -> bool {
        true
    }

    /// Add up, for each row of `key`, of `blocks` ring elements, and each operand in `staging`, the
    /// products in `tiles`, which count in units of [`TILE_RINGS`] columns.
    pub(super) fn products(
        &self,
        key: &Arc<Vec<u64>>,
        blocks: usize,
        tiles: &[usize],
        staging: &mut [u64],
        mut fill: impl FnMut(usize, &mut [u64]) + Send,
        sums: &mut [u64],
    ) -> Result<(), String> {
        let tile_words = TILE_RINGS * D;
        let witnesses = staging.len() / (2 * tile_words);
        let mut open = self.0[witnesses - 1].lock().unwrap_or_else(PoisonError::into_inner);
        let mut gpu = match open.take() {
            Some(gpu) => gpu,
            None => Batch::new(witnesses)?,
        };
        let upload = |index: usize, output: &MappedTile| {
            let start = tiles[index] * TILE_RINGS;
            let write_public = || {
                (0..ROWS).into_par_iter().for_each(|row| {
                    let from = (row * blocks + start) * D;
                    output.write(row * tile_words, &key[from..from + tile_words]);
                });
            };
            let write_masked = || {
                fill(start, staging);
                staging.par_chunks_exact_mut(tile_words).enumerate().for_each(|(i, part)| {
                    output.write((ROWS + i) * tile_words, part);
                    part.zeroize();
                });
            };
            on_large_stacks(|| rayon::join(write_public, write_masked));
        };
        gpu.compute(tiles.len(), upload, |out| sums.copy_from_slice(out))?;
        *open = Some(gpu);
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn lose(&self) {
        for size in &self.0 {
            if let Some(batch) = size.lock().unwrap().as_ref() {
                batch.close();
            }
        }
    }
}
