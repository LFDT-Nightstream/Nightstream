//! # Lean's package for `F'` (DR-018, Phases 6 and 9; DR-030; `Implementation/Export/Circuits/LanePackageVectors.lean`,
//! `Recipe.values`)
//!
//! Lean is the only implementation of the recursion circuit `F'`, which it emits without an
//! application (`crate::circuit::fprime::assembly` attaches one). It emits `F'`'s CCS, which [`Ccs::from_bytes`]
//! reads, and its witness program, which this module reads and runs. Rust builds no part of the
//! circuit. The program is untrusted for soundness, since the CCS's rows check every value it
//! gives, and [`Package::assignment`] checks every row before it returns.
//!
//! Lean emits `F'` for `Profile::V1` (`vectors/lane_package/`, `vectors/lane_package_v2/`) and
//! for `Profile::V2_RADIX7_KEY28` (`vectors/lane_package_key28/`). Each package carries its
//! profile ([`Package::profile`]), and the IVC takes its profile from the package.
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
#[cfg(feature = "prover")]
use crate::circuit::ccs::Cell;
use crate::circuit::ccs::shape::{Profile, ShapeError, StepShape};
use crate::folding::LaneProtocol;
use crate::support::wire::FormatError;
use recipe::{Recipe, parse_program};
use rows::failing_row;
#[cfg(feature = "prover")]
use rows::{each_row, visit_rows};

#[cfg(feature = "prover")]
pub(crate) use assignment::check_application_rows;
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
    /// The supplied profile does not fit this package's circuit shape.
    Profile(ShapeError),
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
    /// slot (`circuit_inputs` in the package's metadata), at `Profile::V1`.
    pub fn from_bytes(ccs: &[u8], witness: &[u8], inputs: usize) -> Result<Package, PackageError> {
        Self::from_protocol_bytes(LaneProtocol::V1, ccs, witness, inputs)
    }

    /// Load `ccs.bin` and `witness.bin` emitted by Lean for an explicit Lean-proved `F'` profile
    /// ([`Profile::V1`] or [`Profile::V2_RADIX7_KEY28`], `vectors/lane_package_key28/`).
    /// Checks both the profile's lane width (`ℓ₁ = 19` for v1, `ℓ₁ = 18` for `key28`) and its
    /// derived `F'` input slot width so a package emitted for one profile cannot be loaded under
    /// the other.
    pub fn from_bytes_with_profile(
        ccs: &[u8],
        witness: &[u8],
        inputs: usize,
        profile: Profile,
    ) -> Result<Package, PackageError> {
        if !(1..=Profile::V1.kappa).contains(&profile.kappa) {
            return Err(PackageError::Profile(ShapeError::Kappa(profile.kappa)));
        }
        if !Profile::takes_nc_b(profile.nc_b) {
            return Err(PackageError::Profile(ShapeError::Range(profile.nc_b)));
        }
        if !matches!(profile.op_bound, 27 | 128) {
            return Err(PackageError::Profile(ShapeError::OpBound(profile.op_bound)));
        }
        if profile.max_folds == 0 || profile.max_folds > 1 << 16 {
            return Err(PackageError::Profile(ShapeError::MaxFolds(profile.max_folds)));
        }
        let expected_ell1 = if profile == Profile::V1 {
            19usize
        } else if profile == Profile::V2_RADIX7_KEY28 {
            Profile::KEY28_LOG_ELEMENTS as usize
        } else if profile.kappa != Profile::V1.kappa && profile.kappa != Profile::V2_RADIX7_KEY28.kappa {
            return Err(PackageError::Profile(ShapeError::Kappa(profile.kappa)));
        } else if profile.max_folds != Profile::V1.max_folds {
            return Err(PackageError::Profile(ShapeError::MaxFolds(profile.max_folds)));
        } else if (profile.kappa == Profile::V2_RADIX7_KEY28.kappa && profile.op_bound != Profile::V2_RADIX7_KEY28.op_bound)
            || (profile.kappa == Profile::V1.kappa && profile.op_bound != Profile::V1.op_bound)
        {
            return Err(PackageError::Profile(ShapeError::OpBound(profile.op_bound)));
        } else {
            return Err(PackageError::Profile(ShapeError::Range(profile.nc_b)));
        };
        let parsed_ccs = Ccs::from_bytes(ccs)?;
        let summary = parsed_ccs.summary();
        let shape = StepShape::new(summary, &profile).map_err(PackageError::Profile)?;
        if shape.ell1() != expected_ell1 {
            return Err(PackageError::Profile(ShapeError::LaneRows(summary.log_rows())));
        }
        // Constrain F''s fixed structural dimensions before computing slot/proof word counts,
        // preventing unbounded work or 32-bit usize overflow on untrusted CCS inputs.
        if summary.state_width() != 4 || summary.s() != 4 || summary.degree() != 7 {
            return Err(PackageError::Width);
        }
        let w = shape.state_width();
        let expected_inputs = crate::lifecycle::slot_head(w)
            + 3 * w
            + LaneProtocol::V1.word_count(&shape)
            + shape.kappa() * pgl_arith::D
            + 2 * w
            + crate::folding::StackTags::record(&shape, LaneProtocol::V1).proof_words()
            + shape.bounded_nonce_words();
        if inputs != expected_inputs {
            return Err(PackageError::Inputs { want: expected_inputs, got: inputs });
        }
        let mut package = Self::from_parsed_ccs(LaneProtocol::V1, parsed_ccs, witness, inputs)?;
        package.profile = profile;
        Ok(package)
    }

    /// Load the trusted circuit and witness program emitted for this lane protocol.
    pub fn from_protocol_bytes(protocol: LaneProtocol, ccs: &[u8], witness: &[u8], inputs: usize) -> Result<Self, PackageError> {
        let ccs = Ccs::from_bytes(ccs)?;
        Self::from_parsed_ccs(protocol, ccs, witness, inputs)
    }

    fn from_parsed_ccs(protocol: LaneProtocol, ccs: Ccs, witness: &[u8], inputs: usize) -> Result<Self, PackageError> {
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

    /// The profile Lean emitted `F'` for (`Profile::V1` or `Profile::V2_RADIX7_KEY28`). `F'`
    /// checks folds of this profile alone, so the IVC's key takes it from the package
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

#[cfg(feature = "prover")]
#[derive(Debug)]
pub(crate) struct InitialProgram {
    head: usize,
    dynamic_end: usize,
    template: Vec<Fq>,
    operations: Vec<(usize, usize, usize)>,
    row_windows: Option<Vec<Vec<core::ops::Range<usize>>>>,
    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    tile_plan: std::sync::OnceLock<Option<crate::folding::FixedTileSum>>,
    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    varying_columns: Vec<bool>,
}

#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
impl InitialProgram {
    pub(crate) fn covers_slot(&self, slot: &[Fq], public: usize, head: usize, end: usize) -> bool {
        let Some(base) = self.template.get(1 + public..).and_then(|c| c.get(..slot.len())) else { return false };
        self.row_windows.is_some()
            && !self.varying_columns.is_empty()
            && public <= head
            && head <= end
            && end <= slot.len()
            && (self.head, self.dynamic_end) == (head, end)
            && base[public..head] == slot[public..head]
            && base[end..] == slot[end..]
    }
    pub(crate) fn fixed_tiles(&self, setup: &crate::folding::LaneSetup) -> Option<&crate::folding::FixedTileSum> {
        let (head, _) = setup.layout().spans()?;
        if head != self.template.len() || setup.layout().digits() != 41 {
            return None;
        }
        if *setup.layout().packed_offsets()?.get(head)? as usize != (head - 1) * 41 {
            return None;
        }
        let key = setup.key();
        let (words, _) = key.probe_key_words()?;
        let sum = self.tile_plan.get_or_init(|| crate::folding::FixedTileSum::build(setup, &self.template, &self.varying_columns)).as_ref()?;
        sum.belongs_to(words).then_some(sum)
    }
}

#[cfg(feature = "prover")]
impl Package {
    pub(crate) fn initial_assignment(
        &self,
        cache: &std::sync::OnceLock<InitialProgram>,
        inputs: &[Fq],
        head: usize,
        dynamic_end: usize,
    ) -> Result<Vec<Fq>, PackageError> {
        let public = 2 * self.state_width();
        if inputs.len() != self.inputs || !(public <= head && head <= dynamic_end && dynamic_end <= self.inputs) {
            return self.assignment(inputs);
        }
        let plan = cache.get_or_init(|| self.compile_initial(inputs, head, dynamic_end));
        let offset = 1 + public;
        let base = &plan.template[offset..offset + inputs.len()];
        if (head, dynamic_end) != (plan.head, plan.dynamic_end)
            || base[public..head] != inputs[public..head]
            || base[dynamic_end..] != inputs[dynamic_end..]
        {
            return self.assignment(inputs);
        }
        let Some(windows) = &plan.row_windows else { return self.assignment(inputs) };
        let mut z = plan.template.clone();
        z[1..offset].copy_from_slice(&inputs[..public]);
        let c = &mut z[offset..];
        c[..inputs.len()].copy_from_slice(inputs);
        for &(at, batch, index) in &plan.operations {
            match &self.recipes[batch] {
                Recipe::Exprs(es) => c[at] = es[index].eval(c),
                recipe @ Recipe::Trace(_) => {
                    recipe.run(c, at);
                }
            }
        }
        let mut slices: Vec<&[Cell]> = Vec::with_capacity(self.ccs.matrices().len());
        for window in windows {
            slices.clear();
            slices.extend(self.ccs.matrices().iter().zip(window).map(|(m, r)| &m[r.clone()]));
            let mut failed = None;
            visit_rows(
                self.ccs.summary().terms(),
                &z,
                |c| c,
                &slices,
                |row, residual| {
                    if residual != Fq::ZERO {
                        failed = Some(row as usize);
                        false
                    } else {
                        true
                    }
                },
            );
            if let Some(row) = failed {
                return Err(PackageError::Row { row });
            }
        }
        Ok(z)
    }

    fn compile_initial(&self, inputs: &[Fq], head: usize, dynamic_end: usize) -> InitialProgram {
        let public = 2 * self.state_width();
        let offset = 1 + public;
        let mut template = vec![Fq::ZERO; offset + self.columns];
        template[0] = Fq::ONE;
        let c = &mut template[offset..];
        c[public..head].copy_from_slice(&inputs[public..head]);
        c[dynamic_end..inputs.len()].copy_from_slice(&inputs[dynamic_end..]);
        let mut dynamic = vec![false; self.columns];
        dynamic[..public].fill(true);
        dynamic[head..dynamic_end].fill(true);
        let mut operations = Vec::new();
        let mut at = inputs.len();
        for (batch, recipe) in self.recipes.iter().enumerate() {
            let end = recipe.run(c, at);
            match recipe {
                Recipe::Trace(forms) => {
                    if forms.iter().any(|f| f.terms.iter().any(|(i, _)| dynamic[*i as usize])) {
                        dynamic[at..end].fill(true);
                        operations.push((at, batch, 0));
                    }
                }
                Recipe::Exprs(es) => {
                    for (i, e) in es.iter().enumerate() {
                        if e.uses_dynamic(&dynamic) {
                            dynamic[at + i] = true;
                            operations.push((at + i, batch, i));
                        }
                    }
                }
            }
            at = end;
        }
        let mut varying = vec![false; self.rows];
        for cell in self.ccs.matrices().iter().flatten() {
            let i = cell.col as usize;
            if (1..offset).contains(&i) || (i >= offset && dynamic[i - offset]) {
                varying[cell.row as usize] = true;
            }
        }
        let mut valid = self.ccs.matrices().iter().all(|m| m.is_sorted_by_key(|c| c.row));
        if valid {
            each_row(&self.ccs, &template, |row, v| {
                valid = varying[row as usize] || v == Fq::ZERO;
                valid
            });
        }
        let row_windows = valid.then(|| {
            let mut runs: Vec<core::ops::Range<usize>> = Vec::new();
            for (i, _) in varying.iter().enumerate().filter(|(_, v)| **v) {
                if let Some(prev) = runs.last_mut()
                    && i - prev.end < 16
                {
                    prev.end = i + 1;
                } else {
                    runs.push(i..i + 1);
                }
            }
            runs.into_iter()
                .map(|r| {
                    self.ccs
                        .matrices()
                        .iter()
                        .map(|m| m.partition_point(|c| (c.row as usize) < r.start)..m.partition_point(|c| (c.row as usize) < r.end))
                        .collect()
                })
                .collect()
        });
        if std::env::var_os("PGL_INITIAL_GEOMETRY").is_some() {
            std::eprintln!(
                "INITIAL_PROGRAM columns={} dynamic_columns={} rows={} dynamic_rows={} valid={valid}",
                self.columns,
                dynamic.iter().filter(|&&x| x).count(),
                self.rows,
                varying.iter().filter(|&&x| x).count()
            );
        }
        #[cfg(test)]
        if std::env::var_os("PGL_INITIAL_GEOMETRY").is_some() {
            let digit_width = 41;
            let ring_count = (template.len() - 1) * digit_width / pgl_arith::D;
            let mut fixed = vec![true; ring_count];
            let mut zero = fixed.clone();
            for col in 1..template.len() {
                let variable = col < offset || dynamic[col - offset];
                let start = (col - 1) * digit_width / pgl_arith::D;
                let end = (col * digit_width).div_ceil(pgl_arith::D).min(ring_count);
                for i in start..end {
                    fixed[i] &= !variable;
                    zero[i] &= !variable && template[col] == Fq::ZERO;
                }
            }
            let full = fixed.as_chunks::<4096>().0.iter().filter(|tile| tile.iter().all(|&x| x)).count();
            let longest = fixed.split(|x| !*x).map(|r| r.len()).max().unwrap_or(0);
            std::eprintln!(
                "INITIAL_GEOMETRY prefix_rings={ring_count} fixed_rings={} guaranteed_zero_rings={} complete_fixed_4096_tiles={full} longest_fixed_span={longest}",
                fixed.iter().filter(|&&x| x).count(),
                zero.iter().filter(|&&x| x).count()
            );
        }
        InitialProgram {
            template,
            operations,
            head,
            dynamic_end,
            row_windows,
            #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
            tile_plan: Default::default(),
            #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
            varying_columns: if std::env::var_os("PGL_FIXED_COMMIT_TILES").is_some() {
                let mut v = vec![true; offset];
                v[0] = false;
                v.extend(dynamic);
                v
            } else {
                Vec::new()
            },
        }
    }
}
