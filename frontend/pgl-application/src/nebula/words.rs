//! `Lifecycle/Nebula/WitnessWords.lean`; `Words.appVar` (`PortApp.lean`).
//!
//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/nightstream/src/nebula/words.rs`
//! (Apache-2.0; see `NOTICE`).
//! SPEC.md sections, Lean names and paths in this file are that repository's at that commit.

use super::geometry::Geometry;

pub(super) const CARRY_IN: usize = 0;
pub(super) const CARRY_OUT: usize = 39;
pub(super) const PROPOSAL: usize = 78;
pub(super) const IS_OPEN: usize = 86;
pub(super) const OPEN_INVERSE: usize = 87;
pub(super) const IS_CLOSE: usize = 88;
pub(super) const CLOSE_INVERSE: usize = 89;
pub(super) const ETA_FRESH: usize = 90;
pub(super) const SEEN_PREV: usize = 94;
pub(super) const IDX_EFF: usize = 106;
const OPS_START: usize = 107;

#[derive(Clone, Copy, Debug)]
pub(super) struct Layout {
    b_ops: usize,
    op_words: usize,
    op_width: usize,
    addr_width: usize,
    scan_width: usize,
    initial_start: usize,
    final_start: usize,
    ts_bits: usize,
    seg_bits: usize,
    ops_products: usize,
    scan_products: usize,
    cnt: usize,
    ops_factor: usize,
    scan_factor: usize,
    memory_count: usize,
    width: usize,
    aux: usize,
}

impl Layout {
    pub(super) fn new(geometry: &Geometry, width: usize, aux: usize) -> Self {
        let op_width = geometry.op_width();
        let op_words = op_width + geometry.w_ts;
        let scan_width = geometry.scan_width();
        let initial_start = OPS_START + geometry.b_ops * op_words;
        let final_start = initial_start + geometry.b_scan * scan_width;
        let ts_bits = final_start + geometry.b_scan * scan_width;
        let seg_bits = ts_bits + geometry.w_ts;
        let ops_products = seg_bits + geometry.seg_width();
        let scan_products = ops_products + 4 * geometry.b_ops;
        let cnt = scan_products + 4 * geometry.b_scan;
        let ops_factor = cnt + geometry.b_ops + 8;
        let scan_factor = ops_factor + 12 * geometry.b_ops;
        let memory_count = scan_factor + 8 * geometry.b_scan;
        Self {
            b_ops: geometry.b_ops,
            op_words,
            op_width,
            addr_width: geometry.addr_width(),
            scan_width,
            initial_start,
            final_start,
            ts_bits,
            seg_bits,
            ops_products,
            scan_products,
            cnt,
            ops_factor,
            scan_factor,
            memory_count,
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
        OPS_START + j * self.op_words + k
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

    pub(super) fn initial(&self, j: usize, k: usize) -> usize {
        self.initial_start + j * self.scan_width + k
    }

    pub(super) fn final_(&self, j: usize, k: usize) -> usize {
        self.final_start + j * self.scan_width + k
    }

    pub(super) fn ts_bits(&self, k: usize) -> usize {
        self.ts_bits + k
    }

    pub(super) fn seg_bits(&self, k: usize) -> usize {
        self.seg_bits + k
    }

    pub(super) fn ops_products(&self, j: usize, c: usize) -> usize {
        self.ops_products + 4 * j + c
    }

    pub(super) fn scan_products(&self, j: usize, c: usize) -> usize {
        self.scan_products + 4 * j + c
    }

    /// SPEC.md row O2.
    pub(super) fn cnt(&self, j: usize) -> usize {
        self.cnt + j
    }

    pub(super) fn start(&self, s: usize, c: usize) -> usize {
        self.cnt + self.b_ops + 2 * s + c
    }

    pub(super) fn ops_factor(&self, j: usize, pair: usize, c: usize) -> usize {
        self.ops_factor + 12 * j + 6 * pair + c
    }

    pub(super) fn scan_factor(&self, j: usize, pair: usize, c: usize) -> usize {
        self.scan_factor + 8 * j + 4 * pair + c
    }
}
