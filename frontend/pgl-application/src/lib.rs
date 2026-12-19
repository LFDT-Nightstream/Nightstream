//! The application circuits that Starstream builds and proves with ProtogaLattice: R1CS
//! relations with their column registries, range checks, memory catalogs and checks, continuity
//! links and event commitments, and Nebula's native memory run, whose rows and witnesses an
//! application proves.
//!
//! The code is ported from SuperNeo-deprecated (formerly LFDT-Nightstream/Nightstream) at commit
//! `730c07e9` without its prover: `neo-application` at the crate root, the relations it needs
//! from `neo-ccs` in `ccs`, and `nightstream`'s `nebula` and `application::Affine`
//! (crates/DESIGN.md, "The Starstream front end without the old Nightstream crates"). The rows
//! are application circuits outside this repository's Lean specification. Each ported file names
//! its source.

pub mod application;
mod audit;
#[cfg(feature = "audit-html")]
mod audit_html;
mod auxiliary;
pub mod ccs;
mod columns;
mod continuity;
mod error;
pub mod event_commitment;
mod expression;
mod field;
mod gadgets;
mod lean;
mod memory;
mod memory_check;
mod memory_routing;
pub mod nebula;
pub mod poseidon2;
mod r1cs;
mod range_check;
mod relation;

pub use audit::{
    continuity_column_occurrences, memory_column_occurrences, ColumnConstraintIndex, ContinuityColumnOccurrence,
    ContinuityColumnRole, GadgetColumnOccurrence, GadgetColumnRole, MemoryColumnOccurrence, MemoryColumnRole,
    R1csColumnOccurrence,
};
#[cfg(feature = "audit-html")]
pub use audit_html::render_column_audit_html;
pub use auxiliary::{AuxiliaryAssignmentError, AuxiliaryBuilder, AuxiliaryLayout};
pub use columns::{ColumnFamilySpec, ColumnId, ColumnRegistry, ColumnRegistryError, ColumnWidth};
pub use continuity::{
    check_continuity_rows, ContinuityCatalog, ContinuityCatalogError, ContinuityCheckError, ContinuityGroup,
    ContinuityLink,
};
pub use error::Error;
pub use event_commitment::{EventCommitment, EVENT_COMMITMENT_AUX_COLUMNS};
pub use expression::LinearExpression;
pub use field::FieldOps;
pub use gadgets::{ConditionalSelect, GadgetDescriptor, GadgetOccurrence, Pow7, ZeroTest};
pub use lean::{export_lean, LeanExportError};
pub use memory::{
    MemoryCatalog, MemoryCatalogError, MemoryKind, MemoryPortActivation, MemoryPortKind, MemoryPortSpec, MemorySpec,
};
pub use memory_check::{
    check_memory_rows, MemoryCheckError, MemoryCheckPolicy, MemoryCheckPolicyError, MemoryPreload, RamInitialization,
};
pub use memory_routing::{plan_ordered_memory_slots, MemoryActivationFacts, MemorySlotPlan};
pub use pgl_arith::Fq;
pub use poseidon2::{
    Poseidon2FullRound12, Poseidon2FullRoundChoice, Poseidon2PartialPair12, Poseidon2PartialPairChoice,
    Poseidon2Permutation12, POSEIDON2_PERMUTATION_AUX_COLUMNS,
};
pub use r1cs::{
    ConstraintCatalog, ConstraintTag, R1csBuildError, R1csBuilder, R1csCheckError, R1csRelation, R1csRow, R1csSide,
    TaggedR1csBuilder, TaggedR1csRow,
};
pub use range_check::{
    decomposition_bit_count, range_checked_variable_widths, RangeCheckAssignmentError, RangeCheckBitFamily,
    RangeCheckLayout, RangeCheckLayoutError,
};
pub use relation::{ApplicationRelation, ApplicationRelationError};

/// The field `F_q`, `q = 2^64 − 59`, of every relation, witness and memory word.
pub type F = Fq;
