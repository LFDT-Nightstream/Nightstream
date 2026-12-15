//! `Lifecycle/Nebula/WitnessWords.lean`; `Words.appVar` (`PortApp.lean`).
//!
//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/nightstream/src/nebula/words.rs`
//! (Apache-2.0; see `NOTICE`).
//! SPEC.md sections, Lean names and paths in this file are that repository's at that commit.

use super::geometry::Geometry;

#[derive(Clone, Copy, Debug)]
pub(super) struct Layout {
    b_ops: usize,
    op_words: usize,
    op_width: usize,
    addr_width: usize,
    memory_count: usize,
    width: usize,
    aux: usize,
}

impl Layout {
    pub(super) fn new(geometry: &Geometry, width: usize, aux: usize) -> Self {
        let op_width = geometry.op_width();
        let op_words = op_width + geometry.w_ts;
        Self {
            memory_count: geometry.b_ops * op_words,
            b_ops: geometry.b_ops,
            op_words,
            op_width,
            addr_width: geometry.addr_width(),
            width,
            aux,
        }
    }

    pub(super) fn count(&self) -> usize {
        self.memory_count + 2 * self.width + self.aux
    }

    pub(super) fn width(&self) -> usize {
        self.width
    }

    pub(super) fn app_in(&self, k: usize) -> usize {
        self.memory_count + k
    }

    pub(super) fn app_out(&self, k: usize) -> usize {
        self.memory_count + self.width + k
    }

    pub(super) fn aux(&self, k: usize) -> usize {
        self.memory_count + 2 * self.width + k
    }

    /// Lean `AppView.slotStart`.
    pub(super) fn slot_local(&self, j: usize, k: usize) -> usize {
        (2 * self.width + self.aux)
            .saturating_add(j.saturating_mul(self.op_words))
            .saturating_add(k)
    }

    /// `Words.appVar`.
    pub(super) fn app_var(&self, k: usize) -> usize {
        let slot_start = self.slot_local(0, 0);
        if k < slot_start {
            return self.memory_count + k;
        }
        let (j, i) = ((k - slot_start) / self.op_words, (k - slot_start) % self.op_words);
        if j < self.b_ops {
            self.op(j, i)
        } else {
            self.count().saturating_add(k)
        }
    }

    pub(super) fn op(&self, j: usize, k: usize) -> usize {
        j * self.op_words + k
    }

    pub(super) fn op_addr(&self, k: usize) -> usize {
        3 + k
    }

    pub(super) fn op_vr(&self, k: usize) -> usize {
        3 + self.addr_width + k
    }

    pub(super) fn op_vw(&self, k: usize) -> usize {
        3 + self.addr_width + 32 + k
    }

    pub(super) fn op_rt(&self, k: usize) -> usize {
        3 + self.addr_width + 64 + k
    }

    pub(super) fn op_diff(&self, k: usize) -> usize {
        self.op_width + k
    }
}
