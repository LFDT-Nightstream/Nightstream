//! Native side of Nebula memory checking (SPEC.md section 7) for any application of
//! the `Application` contract: the geometry and the program, the record
//! chains and challenge transcript, the carry, the segment runner that writes
//! each invocation's witness words, the memory backend of catalog applications
//! (`CatalogBinding`), the application of an R1CS relation of one row
//! (`R1csApplication`), and the rows and witness layout that a backend proves
//! (`live`).
//!
//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/nightstream/src/nebula/mod.rs`
//! (Apache-2.0; see `NOTICE`), without the old prover: its memory circuit, the SPEC.md
//! Algorithm 8 terminal checks, proving, verification and compression.
//! SPEC.md sections, Lean names and paths in this file are that repository's at that commit.

mod app;
mod carry;
mod catalog;
mod expr;
mod geometry;
pub mod live;
#[cfg(test)]
mod machine;
mod r1cs;
mod records;
mod rows;
mod segment;
mod transcript;
mod words;

use crate::MemoryPreload;
pub use app::{Application, Memory, Transition};
pub(crate) use carry::Carry;
#[cfg(test)]
use catalog::CatalogBinding;
pub use catalog::{pack_regions, CatalogBindingError, CatalogRowError, Region};
pub use expr::{Expr, Row};
pub use geometry::Geometry;
#[cfg(test)]
pub(crate) use machine::{Machine, MachineError, MachineState, Step};
pub use r1cs::{
    batched_slots, R1csApplication, R1csApplicationError, R1csStepError, RangeCheck, RowRelation, SharedColumns, Size,
    Terms,
};
pub use records::PortAccess;
pub use rows::View;
use segment::Cell;
pub(crate) use segment::Context;
pub use segment::{Invocation, SegmentError};
pub use transcript::Digest;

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

/// A program of a memory geometry: its ROM and RAM images of 32-bit words
/// (SPEC.md section 7.1). The program enters a proof only through `D_init`, its key,
/// which `Program::new` computes once from the images (SPEC.md section 7.4). One
/// circuit serves every program of its geometry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    geometry: Geometry,
    rom: Vec<u32>,
    ram: Vec<u32>,
    d_init: Digest,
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
    /// Lean `Plan.Valid` does (`2^r` ROM words and `2^μ` RAM words), then
    /// compute `D_init`.
    pub fn new(geometry: Geometry, rom: Vec<u32>, ram: Vec<u32>) -> Result<Self, ProgramError> {
        if !geometry.is_valid() {
            return Err(ProgramError::Geometry);
        }
        if rom.len() != geometry.rom_size() || ram.len() != geometry.ram_size() {
            return Err(ProgramError::Size);
        }
        let d_init = segment::initial_root(&geometry, &rom, &ram);
        Ok(Self {
            geometry,
            rom,
            ram,
            d_init,
        })
    }

    /// `D_init`: the IS root of the images (SPEC.md section 7.4), the program's key.
    pub fn d_init(&self) -> Digest {
        self.d_init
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

/// A native memory run from the start carry, one segment at a time, with no
/// proof. `live::Run` records each invocation of one for a backend.
#[derive(Clone, Debug)]
pub struct Run<A: Application> {
    context: Context<A>,
    carry: Carry,
    state: A::State,
    memory: Vec<Cell>,
    steps: u64,
}

impl<A: Application> Run<A> {
    pub fn new(app: A, program: &Program, initial: A::State) -> Self {
        let context = Context::new(app, program);
        let memory = segment::initial_memory(&context.program().rom, &context.program().ram);
        Self {
            carry: context.start_carry(),
            context,
            state: initial,
            memory,
            steps: 0,
        }
    }

    /// The application state after the last segment.
    pub fn state(&self) -> &A::State {
        &self.state
    }

    /// The number of memory accesses so far (the carry's `ts`).
    pub fn timestamp(&self) -> u64 {
        self.carry.ts
    }

    /// Run the next segment and return its invocations in order.
    pub fn segment(&mut self, inputs: &[A::Input]) -> Result<Vec<Invocation>, SegmentError> {
        let segment = self
            .context
            .run_segment(self.carry, &self.state, &self.memory, inputs)?;
        self.carry = segment.carry;
        self.state = segment.state;
        self.memory = segment.memory;
        self.steps += inputs.len() as u64;
        Ok(segment.invocations)
    }
}

#[cfg(test)]
#[path = "../../tests/nebula/memory.rs"]
mod memory;

#[cfg(test)]
#[path = "../../tests/nebula/memory_gate.rs"]
mod memory_gate;
