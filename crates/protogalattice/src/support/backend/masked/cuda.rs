//! Tiles of masked commitments on an NVIDIA GPU.

use super::{ROWS, TILE_RINGS};
use crate::compress::Engine;
use crate::support::par::on_large_stacks;
use akita_cuda::{Cuda, CudaError, RingBatch, RingProducts, Source};
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use pgl_arith::{D, rq::evaluations::POWERS};
use rayon::prelude::*;
use std::sync::{Arc, Mutex, PoisonError};
use zeroize::Zeroize;

const _: () = assert!(TILE_RINGS == RingProducts::COLUMNS);

/// The least memory of a GPU that proves by default. Three folded transactions of four runs each
/// and their proof use 7.1 GiB.
const DEFAULT_MEMORY: usize = 10 << 30;

pub(crate) struct Device {
    cuda: &'static Cuda,
    products: RingProducts,
    /// The last batch's public key, which stays on the GPU between batches.
    key: Mutex<Option<Arc<Source>>>,
}

fn failed(error: CudaError) -> String {
    error.to_string()
}

impl Device {
    pub(super) const ENGINE: Engine = Engine::Cuda;

    pub(super) fn open() -> Result<Self, String> {
        let cuda = Cuda::open().map_err(failed)?;
        let products = RingProducts::new(cuda, &POWERS).map_err(failed)?;
        Ok(Self { cuda, products, key: Mutex::default() })
    }

    pub(super) fn is_default() -> bool {
        Cuda::open().is_ok_and(|cuda| cuda.memory() >= DEFAULT_MEMORY)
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
        let key = Source::shared(self.cuda, key).map_err(failed)?;
        *self.key.lock().unwrap_or_else(PoisonError::into_inner) = Some(Arc::clone(&key));
        let shape = RingBatch {
            key: &key,
            stride: blocks,
            rows: ROWS,
            tiles,
            operands: staging.len() / (TILE_RINGS * D),
        };
        let stage = |index: usize, staging: &mut [u64]| {
            on_large_stacks(|| {
                staging.par_chunks_mut(TILE_RINGS * D).for_each(Zeroize::zeroize);
                fill(tiles[index] * TILE_RINGS, staging);
            });
        };
        self.products.run(shape, staging, stage, sums).map_err(failed)
    }
}
