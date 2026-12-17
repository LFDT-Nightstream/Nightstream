//! SPEC.md section 7.2; `Spec/Nebula/Records.lean`, `Spec/Nebula/Packing.lean`.
//!
//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/nightstream/src/nebula/records.rs`
//! (Apache-2.0; see `NOTICE`).
//! SPEC.md sections, Lean names and paths in this file are that repository's at that commit.

use super::geometry::Geometry;

/// One port access of SPEC.md section 7.6: `(is_write, is_ram, addr, v_r, v_w)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PortAccess {
    pub is_write: bool,
    pub is_ram: bool,
    pub addr: u64,
    pub vr: u64,
    pub vw: u64,
}

impl PortAccess {
    /// Lean `PortAccess.Valid`.
    pub(super) fn valid(&self, geometry: &Geometry) -> bool {
        let size = if self.is_ram {
            geometry.ram_size()
        } else {
            geometry.rom_size()
        };
        self.addr < size as u64
            && self.vr < 1 << 32
            && self.vw < 1 << 32
            && (self.is_write || self.vw == self.vr)
            && (!self.is_write || self.is_ram)
    }

    /// `g = addr + is_ram · R` (SPEC.md section 7.2).
    pub fn global_index(&self, geometry: &Geometry) -> usize {
        let addr = self.addr as usize;
        if self.is_ram {
            geometry.rom_size() + addr
        } else {
            addr
        }
    }
}
