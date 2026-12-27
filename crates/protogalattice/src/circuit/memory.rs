//! # The memory check of one step (DR-038) and the geometry of its traces
//!
//! [`joint`] builds the block that checks a step's own reads and writes. [`MemoryGeometry`] and
//! [`OpSlot`] describe the memory and the operations of an application's trace (Lean's `Geometry`
//! and `OpSlot`), which `pgl-starstream` reads into that block.

pub(crate) mod joint;

/// A memory geometry (Lean `Geometry`, SuperNeo's SPEC.md section 7.1): a ROM of `2^r` words and
/// a RAM of `2^mu`, timestamps of `w_ts` bits, `b_ops` operation slots a step, and `n` and `s_max`,
/// which bound a run at `S_max · N` steps. `b_scan` is the cells a step of DR-037's whole-run scan
/// takes. DR-038's check has no scan and does not read it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryGeometry {
    pub r: usize,
    pub mu: usize,
    pub w_ts: usize,
    pub b_ops: usize,
    pub b_scan: usize,
    pub n: usize,
    pub s_max: usize,
}

impl MemoryGeometry {
    /// `addrWidth`: the bits of an address, enough for the ROM's and the RAM's.
    pub fn addr_width(&self) -> usize {
        self.r.max(self.mu)
    }

    /// `opWidth`: an operation slot's lane bits, `pad`, `is_write`, `is_ram`, the address, the read
    /// and the written value and the read stamp.
    pub fn op_width(&self) -> usize {
        3 + self.addr_width() + 64 + self.w_ts
    }

    /// `opWords`: an operation slot's words, its lane bits then its difference bits.
    pub fn op_words(&self) -> usize {
        self.op_width() + self.w_ts
    }
}

/// One operation slot's record (Lean `OpSlot`): an inactive slot has `pad`, and an active one
/// its access with `rt`, its cell's stamp before it. The caller's own data, before it is
/// classified.
#[cfg(feature = "prover")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OpSlot {
    pub pad: bool,
    pub is_write: bool,
    pub is_ram: bool,
    pub addr: u64,
    pub vr: u64,
    pub vw: u64,
    pub rt: u64,
}
