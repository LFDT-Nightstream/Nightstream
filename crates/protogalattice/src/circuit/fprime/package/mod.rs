//! # Lean's package for `F'` (DR-018, Phases 6 and 9; DR-030; `Implementation/Export/Circuits/LanePackageVectors.lean`,
//! `Recipe.values`)
//!
//! Lean is the only implementation of the recursion circuit `F'`, which it emits without an
//! application (`crate::circuit::fprime::assembly` attaches one). It emits `F'`'s CCS, which [`Ccs::from_bytes`]
//! reads, and its witness program, which this module reads and runs. Rust builds no part of the
//! circuit. The program is untrusted for soundness, since the CCS's rows check every value it
//! gives, and [`Package::assignment`] checks every row before it returns.
//!
//! Lean emits `F'` (`vectors/lane_package/`), whose `2^(6+ℓ₁)` rows are its lanes, for
//! `Profile::V1` alone, at every size. So a package's profile is v1's ([`Package::profile`]), and
//! the IVC takes its profile from the package.
//!
//! The loader checks once what running relies on, so running cannot fail. The first batch starts
//! after the inputs and each one where the last ended, every column a value reads lies before its
//! batch, a trace has 16 forms and 150 columns, and an expression nests at most `MAX_DEPTH` deep.
//! It also checks what attaching an application relies on (`crate::circuit::fprime::assembly`): every cell of the
//! CCS reads `1`, the public states or the circuit's columns, so the application's own columns,
//! which come after them, are read by its own rows alone.
//!
//! `F'`'s program computes on public `Fq`, since every input of `F'`'s is public, the
//! application's next state included. A block Lean emits whole ([`LeanBlock`]) runs the same
//! program format on secrets, its private words, under `prover`: on `Secret<Fq>`, with the
//! arithmetic alone, since its loader rejects the natural-number steps
//! ([`BatchError::NaturalNumber`]). The rest builds without `prover`, and the verifier-build fuzz
//! targets reach it (`fuzz/`).
//!
//! The assignment is `1`, the public states and the circuit's columns: CCS column `1 + 2w + c`
//! holds circuit column `c`, and columns `1..=2w` repeat the circuit's first `2w`, which the link
//! rows equate.

#[cfg(feature = "prover")]
mod assignment;
mod block;
mod recipe;
mod rows;

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use pgl_arith::Fq;

use crate::circuit::ccs::Ccs;
use crate::circuit::ccs::shape::Profile;
use crate::folding::LaneProtocol;
use crate::support::wire::FormatError;
use recipe::{Recipe, parse_program};
use rows::failing_row;

pub use block::LeanBlock;

/// Why a package did not load, or its program's assignment failed. Public data only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PackageError {
    /// The CCS's or the program's bytes do not decode.
    Format(FormatError),
    /// The witness batch at zero-based index `batch` violates `rule`.
    /// `start` is its expected first column, just past the inputs or the preceding batch.
    /// [`Package::from_bytes`] counts circuit columns.
    /// [`LeanBlock::from_bytes`] counts the block's local columns, where `1`, `z_i`, `z_{i+1}` and the private words come first.
    Batch { batch: usize, start: usize, rule: BatchError },
    /// The circuit's columns do not fit the CCS after `1` and the public states, or are fewer
    /// than the `2w` public ones, or a cell of the CCS reads a column past them.
    Width,
    /// `assignment` was given `got` input values, not the package's `want`.
    Inputs { want: usize, got: usize },
    /// Row `row` fails on the program's assignment.
    Row { row: usize },
    /// A block's forms of `z_{i+1}` do not decode, are not `w`, or read a state or a column past
    /// the block's.
    Next,
    /// A block's span runs do not cover its own columns, one span each.
    Spans,
}

/// The loader rule a batch breaks ([`PackageError::Batch`]). Public data only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BatchError {
    /// The encoded first column `found` differs from the expected `start`.
    Start { found: usize },
    /// A form reads `column >= start`. Move the dependent value to a batch after the one that writes `column`.
    Reads { column: usize },
    /// The recipe's tag is `tag`, neither `0` (expressions) nor `1` (a Poseidon2 trace).
    RecipeTag { tag: u64 },
    /// An expression's tag is `tag`, not one of `0..=8`.
    ExprTag { tag: u64 },
    /// A natural-number step's kind is `kind`, neither `0` (a divisor) nor `1` (a modulus).
    StepKind { kind: u64 },
    /// A trace batch has `columns` columns, not Poseidon2's 150 S-boxes.
    TraceColumns { columns: usize },
    /// A trace batch has `forms` input forms, not Poseidon2's width of 16.
    TraceForms { forms: usize },
    /// An expression nests more than 32 deep.
    Depth,
    /// An `Expr.ofLimbs` has `limbs` limbs, more than five.
    Limbs { limbs: usize },
    /// A step of an `Expr.ofLimbs` divides or reduces by 0.
    ZeroStep,
    /// A column or a count does not fit the platform's `usize`, or the batch's end overflows it.
    Index,
    /// [`LeanBlock::from_bytes`] alone: a value uses `Expr.ofNat` or `Expr.ofLimbs`.
    /// A block's program runs on secrets with field arithmetic only.
    NaturalNumber,
    /// [`LeanBlock::from_bytes`] alone: a value reads column `column`, a word of `z_{i+1}`.
    ReadsNextState { column: usize },
}

impl From<FormatError> for PackageError {
    fn from(e: FormatError) -> PackageError {
        PackageError::Format(e)
    }
}

/// A step circuit's CCS and its witness program, checked against each other. It gives out no CCS,
/// since an application's CCS is its assembly's
/// ([`LaneAssembly::to_ccs`](crate::LaneAssembly::to_ccs)). Copies share the CCS and the program,
/// which for `F'` at v1 hold 19.2 and 10.1 million words (read, `fprime_v1.json`), so a copy of an
/// assembly costs no copy of either.
#[derive(Clone, Debug)]
pub struct Package {
    ccs: Arc<Ccs>,
    inputs: usize,
    columns: usize,
    /// The rows with a cell: every row up to the last one that has one.
    rows: usize,
    recipes: Arc<[Recipe]>,
    profile: Profile,
    protocol: LaneProtocol,
}

impl Package {
    /// Load `ccs.bin` and `witness.bin` for a circuit whose first `inputs` columns are its input
    /// slot (`circuit_inputs` in the package's metadata).
    pub fn from_bytes(ccs: &[u8], witness: &[u8], inputs: usize) -> Result<Package, PackageError> {
        Self::from_protocol_bytes(LaneProtocol::V1, ccs, witness, inputs)
    }

    /// Load the trusted circuit and witness program emitted for this lane protocol.
    pub fn from_protocol_bytes(protocol: LaneProtocol, ccs: &[u8], witness: &[u8], inputs: usize) -> Result<Self, PackageError> {
        let ccs = Ccs::from_bytes(ccs)?;
        let (recipes, columns) = parse_program(witness, inputs)?;
        let s = ccs.summary();
        let public = 2 * s.state_width() as usize;
        let end = columns.checked_add(1 + public).filter(|&n| columns >= public && n <= 1 << s.log_cols()).ok_or(PackageError::Width)?;
        let mut rows = 0;
        for c in ccs.matrices().iter().flatten() {
            if c.col as usize >= end {
                return Err(PackageError::Width);
            }
            rows = rows.max(c.row as usize + 1);
        }
        Ok(Package { ccs: Arc::new(ccs), inputs, columns, rows, recipes: recipes.into(), profile: Profile::V1, protocol })
    }

    pub fn protocol(&self) -> LaneProtocol {
        self.protocol
    }

    /// The profile Lean emitted `F'` for, `Profile::V1`. `F'` checks folds of this profile alone,
    /// and Lean's theorems cover no other, so the IVC's key takes this one
    /// ([`LaneIvcKey::new`](crate::LaneIvcKey::new)) and `LaneIvc::start` refuses a setup under any
    /// other.
    pub fn profile(&self) -> Profile {
        self.profile
    }

    /// This package as a fixture of another profile, for the crate's own tests on small `F'`s.
    #[cfg(test)]
    pub(crate) fn with_profile(self, profile: Profile) -> Package {
        Package { profile, ..self }
    }

    /// `F'` alone, which the assembly reads. It is a complete CCS in which `z_{i+1}` is free, so a
    /// key on it would accept state chains that follow no application. That is why it stays in
    /// the crate.
    pub(crate) fn ccs(&self) -> &Ccs {
        &self.ccs
    }

    /// The width of `F'`'s public states, which is every application's state width (4 at v1).
    pub fn state_width(&self) -> usize {
        self.ccs.summary().state_width() as usize
    }

    /// The circuit's input columns, which the caller supplies.
    pub fn inputs(&self) -> usize {
        self.inputs
    }

    /// The circuit's columns, the inputs included.
    pub fn columns(&self) -> usize {
        self.columns
    }

    /// The CCS's rows up to its last with a cell: the link rows and the circuit's.
    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    /// The CCS assignment the program gives from the circuit's input columns, after every row of
    /// the CCS has been checked on it: `1`, the public states, then the circuit's columns.
    pub fn assignment(&self, inputs: &[Fq]) -> Result<Vec<Fq>, PackageError> {
        if inputs.len() != self.inputs {
            return Err(PackageError::Inputs { want: self.inputs, got: inputs.len() });
        }
        let mut c = vec![Fq::ZERO; self.columns];
        c[..inputs.len()].copy_from_slice(inputs);
        self.recipes.iter().fold(inputs.len(), |at, recipe| recipe.run(&mut c[..], at));
        let public = 2 * self.state_width();
        let mut z = Vec::with_capacity(1 + public + c.len());
        z.push(Fq::ONE);
        z.extend_from_slice(&c[..public]);
        z.extend(c);
        match failing_row(&self.ccs, &z) {
            Some(row) => Err(PackageError::Row { row }),
            None => Ok(z),
        }
    }
}
