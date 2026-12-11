//! SPEC.md section 7.2; `Spec/Nebula/Records.lean`, `Spec/Nebula/Packing.lean`.
//!
//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/nightstream/src/nebula/records.rs`
//! (Apache-2.0; see `NOTICE`).
//! SPEC.md sections, Lean names and paths in this file are that repository's at that commit.

use crate::FieldOps;
use crate::F;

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

/// SPEC.md section 7.2.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct OpSlot {
    pub pad: bool,
    pub is_write: bool,
    pub is_ram: bool,
    pub addr: u64,
    pub vr: u64,
    pub vw: u64,
    pub rt: u64,
}

impl OpSlot {
    pub(super) fn inactive() -> Self {
        Self {
            pad: true,
            ..Self::default()
        }
    }

    pub(super) fn active(access: PortAccess, rt: u64) -> Self {
        Self {
            pad: false,
            is_write: access.is_write,
            is_ram: access.is_ram,
            addr: access.addr,
            vr: access.vr,
            vw: access.vw,
            rt,
        }
    }

    /// SPEC.md section 7.2.
    pub(super) fn bits(&self, geometry: &Geometry) -> Vec<bool> {
        let mut bits = vec![self.pad, self.is_write, self.is_ram];
        push_bits(&mut bits, self.addr, geometry.addr_width());
        push_bits(&mut bits, self.vr, 32);
        push_bits(&mut bits, self.vw, 32);
        push_bits(&mut bits, self.rt, geometry.w_ts);
        bits
    }
}

/// SPEC.md section 7.2.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ScanSlot {
    pub value: u64,
    pub stamp: u64,
}

impl ScanSlot {
    pub(super) fn bits(&self, geometry: &Geometry) -> Vec<bool> {
        let mut bits = Vec::with_capacity(geometry.scan_width());
        push_bits(&mut bits, self.value, 32);
        push_bits(&mut bits, self.stamp, geometry.w_ts);
        bits
    }
}

pub(super) fn push_bits(bits: &mut Vec<bool>, value: u64, width: usize) {
    bits.extend((0..width).map(|bit| (value >> bit) & 1 == 1));
}

pub(super) fn ops_lane(geometry: &Geometry, ops: &[OpSlot]) -> Vec<bool> {
    ops.iter().flat_map(|slot| slot.bits(geometry)).collect()
}

pub(super) fn scan_lane(geometry: &Geometry, scan: &[ScanSlot]) -> Vec<bool> {
    scan.iter().flat_map(|slot| slot.bits(geometry)).collect()
}

/// SPEC.md section 7.4.
pub(super) fn pack(bits: &[bool]) -> Vec<F> {
    bits.chunks(63)
        .map(|chunk| {
            let value = chunk
                .iter()
                .enumerate()
                .fold(0u64, |value, (bit, set)| value | (u64::from(*set) << bit));
            F::from_u64(value)
        })
        .collect()
}
