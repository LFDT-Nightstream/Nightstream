//! Application rows, memory images and native execution for witness capture.
//!
//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/nightstream/src/nebula/mod.rs`
//! (Apache-2.0; see `NOTICE`), without the old prover: its memory circuit, the SPEC.md
//! Algorithm 8 terminal checks, proving, verification and compression.
//! SPEC.md sections, Lean names and paths in this file are that repository's at that commit.

mod app;
mod catalog;
mod expr;
mod geometry;
pub mod live;
#[cfg(test)]
mod machine;
mod r1cs;
mod records;
mod rows;
mod words;

use crate::MemoryPreload;
pub use app::{Application, Memory, Transition};
#[cfg(test)]
use catalog::CatalogBinding;
pub use catalog::{pack_regions, CatalogBindingError, CatalogRowError, Region};
pub use expr::{Expr, Row};
pub use geometry::Geometry;
pub use live::{Run, RunError};
#[cfg(test)]
pub(crate) use machine::{Machine, MachineError, MachineState, Step};
pub use r1cs::{
    batched_slots, R1csApplication, R1csApplicationError, R1csStepError, RangeCheck, RowRelation, SharedColumns, Size,
    Terms,
};
pub use records::PortAccess;
pub use rows::View;

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Package {
    /// `FirstPlan.lean`.
    V1,
    /// `SecondPlan.lean`.
    N1,
}

#[cfg(test)]
impl Package {
    pub(crate) fn geometry(self) -> Geometry {
        match self {
            Package::V1 => Geometry::first(),
            Package::N1 => Geometry::second(),
        }
    }

    /// Lean `FirstPlan.plan`, `SecondPlan.plan`.
    pub(crate) fn program(self) -> Program {
        let (rom, ram) = match self {
            Package::V1 => (vec![23, 2, 1, 0], vec![0; 4]),
            Package::N1 => (vec![1, 6, 5, 2], vec![7, 0, 0, 0, 0, 0, 0, 0]),
        };
        Program::new(self.geometry(), rom, ram).expect("a default program fits its geometry")
    }
}

/// ROM and initial RAM images of 32-bit words for one memory geometry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    geometry: Geometry,
    rom: Vec<u32>,
    ram: Vec<u32>,
}

/// Why images are not a program of a geometry.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ProgramError {
    #[error("the geometry breaks SPEC.md section 7.1")]
    Geometry,
    #[error("the ROM image needs 2^r words and the RAM image 2^μ words")]
    Size,
}

impl Program {
    /// Check the geometry (Lean `Geometry.Valid`) and the image sizes, as
    /// Lean `Plan.Valid` does (`2^r` ROM words and `2^μ` RAM words), returning an error for either mismatch.
    pub fn new(geometry: Geometry, rom: Vec<u32>, ram: Vec<u32>) -> Result<Self, ProgramError> {
        if !geometry.is_valid() {
            return Err(ProgramError::Geometry);
        }
        if rom.len() != geometry.rom_size() || ram.len() != geometry.ram_size() {
            return Err(ProgramError::Size);
        }
        Ok(Self { geometry, rom, ram })
    }

    /// The valid geometry whose sizes the images have.
    pub fn geometry(&self) -> &Geometry {
        &self.geometry
    }
}

fn check_port_count<A: Application>(geometry: &Geometry, app: &A) -> Result<(), crate::Error> {
    if app.port_count() != geometry.b_ops {
        return Err(crate::Error::Circuit(
            "the application's port count is not the geometry's b_ops",
        ));
    }
    Ok(())
}

#[cfg(test)]
#[path = "../../tests/nebula/memory.rs"]
mod memory;

#[cfg(test)]
#[path = "../../tests/nebula/memory_gate.rs"]
mod memory_gate;
