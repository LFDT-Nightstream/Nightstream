//! Paged 16-bit cells in the memory of an NVIDIA GPU.

use alloc::string::ToString;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use akita_cuda::{Cuda, CudaError, Part, SmallCells};
use pgl_arith::{D, Fq};
use rayon::prelude::*;

use super::{CompressError, Layout, Source};
use crate::support::backend::{CudaWitness, Reason};

/// Cells that cross at a time.
const STAGED: usize = 1 << 22;

fn failed(error: CudaError) -> CompressError {
    CompressError::Gpu(error.to_string())
}

/// The claims' witnesses, in the layout's order.
pub(in crate::compress) struct GpuWitness(SmallCells);

/// Keeps the GPU's copy of `W`, which Akita finds by the words that it copies.
pub(in crate::compress) struct GpuCopy(#[expect(dead_code, reason = "held for its lifetime")] Arc<akita_cuda::Source>);

impl GpuWitness {
    pub(super) fn gather(layout: &Layout, witnesses: &[Source<'_>]) -> Result<Option<Self>, CompressError> {
        let mut resident = Vec::with_capacity(witnesses.len());
        for source in witnesses {
            resident.push(match source {
                Source::Resident(witness, live) => match witness.downcast_ref::<CudaWitness>() {
                    Ok(witness) if witness.rings().len() <= *live => Some(witness.rings()),
                    _ => return Ok(None),
                },
                Source::Host(_) => None,
                Source::Field(_) => return Ok(None),
            });
        }
        let mut host = Vec::with_capacity(witnesses.len());
        for source in witnesses {
            let Source::Host(rings) = source else {
                host.push(Vec::new());
                continue;
            };
            let mut cells = vec![0i16; rings.len() * D];
            let fits = cells.par_chunks_mut(D).zip(rings.par_iter()).all(|(cells, ring)| {
                let ring = ring.declassify(Reason::Export);
                cells.iter_mut().zip(ring.coeffs()).all(|(cell, c)| i16::try_from(c.centre()).map(|c| *cell = c).is_ok())
            });
            if !fits {
                return Ok(None);
            }
            host.push(cells);
        }
        let parts: Vec<_> = resident
            .into_iter()
            .zip(&host)
            .zip(&layout.cells)
            .map(|((rings, host), cells)| (cells.witness.offset, rings.map_or(Part::Host(host), Part::Rings)))
            .collect();
        let cuda = Cuda::open().map_err(failed)?;
        Ok(SmallCells::gather(cuda, &parts).map_err(failed)?.map(Self))
    }

    /// Write the cells into `W`'s words, which hold zeros.
    pub(in crate::compress) fn write(&self, layout: &Layout, words: &mut [u64]) -> Result<(), CompressError> {
        let mut staged = vec![0i16; STAGED];
        for (index, cells) in layout.cells.iter().enumerate() {
            let live = self.0.part_len(index);
            let words = &mut words[cells.witness.range()][..live];
            for (step, words) in words.chunks_mut(STAGED).enumerate() {
                let staged = &mut staged[..words.len()];
                self.0.read(index, step * STAGED, staged).map_err(failed)?;
                words.par_iter_mut().zip(staged.par_iter()).with_min_len(1 << 14).for_each(|(word, &cell)| *word = Fq::from_i64(cell.into()).get());
            }
        }
        Ok(())
    }

    /// Make the cells, with the tables' counts from `words`, the GPU's copy of `words`.
    pub(in crate::compress) fn into_copy(self, layout: &Layout, words: &Arc<Vec<u64>>) -> Result<Option<GpuCopy>, CompressError> {
        let counts: Vec<_> = layout.tables().map(|(_, _, bound, counts)| (counts.offset, &words[counts.range()][..2 * bound as usize + 1])).collect();
        Ok(self.0.into_source(words, &counts).map_err(failed)?.map(GpuCopy))
    }
}
