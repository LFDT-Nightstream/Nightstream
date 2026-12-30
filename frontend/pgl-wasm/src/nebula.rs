//! Enzo's WASM relation as a Nebula memory application (`SPEC.md` section
//! 7.6): `pgl_application::nebula::R1csApplication` of the one-row WASM relation
//! with its operation-table rows, its continuity links, and its memory
//! catalog. One Nebula step proves `rows` consecutive trace rows. Its private
//! words are the witnesses `z` of its rows (`build_batched_witness`), with one
//! shared host-event absorb block per group for steps of more than one row. Its
//! state is a `WasmStepState`, whose words are the continuity words
//! (`state_words`), so a verifier reads the last state of a proof as a typed
//! value. Every field has words (test `every_state_field_changes_the_state_words`),
//! and a field of `q` or more has no canonical word. Absence of a default
//! memory uses a reserved word above the wasm32 page limit, so it differs
//! from a present zero-page memory. One circuit serves every program whose memories fit its
//! regions. A deployment proves in the fixed sizes of `WasmSize`.
//!
//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/neo-wasm/src/nebula.rs`
//! (Apache-2.0; see `NOTICE`).
//! SPEC.md sections, decisions, and Lean and Rocq names and paths in this file are that
//! repository's at that commit.

mod shared_host;

use std::num::NonZeroUsize;

use pgl_application::ccs::CcsMatrix;
use pgl_application::nebula::{
    batched_slots, pack_regions, Application, CatalogBindingError, Geometry, Memory, Program, R1csApplication,
    R1csApplicationError, R1csStepError, Region, Row, RowRelation, Size, Terms, Transition, View,
};
use pgl_application::FieldOps;
use pgl_application::MemoryPortActivation;
use pgl_application::F;

use crate::batch::{build_batched_witness, single_wasm_relation, BatchError};
use crate::ir::{WasmStepState, WasmVmStep};
use crate::layout::COL_ONE;
use crate::{build_wasm_relation_layout, plan_ordered_wasm_memory_slots, WasmMemoryId, WasmMemoryPreload};

/// The WASM relation as a Nebula application.
#[derive(Clone)]
pub struct WasmApplication(R1csApplication<WasmMemoryId>);

/// One step input: the witnesses of its rows and the state after its last
/// trace row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WasmStep {
    pub z: Vec<F>,
    /// Its words must be the `_AFTER` columns of the last row of `z`.
    pub next: WasmStepState,
}

#[derive(Debug, thiserror::Error)]
pub enum WasmStepError {
    #[error(transparent)]
    Step(#[from] R1csStepError),
    #[error("the step's next state has other words than its last row")]
    Next,
}

#[derive(Debug, thiserror::Error)]
pub enum WasmApplicationError {
    #[error(transparent)]
    Relation(#[from] BatchError),
    #[error("a matrix of the WASM relation is not in CSC form")]
    Matrix,
    #[error("the source relation must contain exactly one matching host-event commitment gadget")]
    SharedAbsorb,
    #[error(transparent)]
    Application(#[from] R1csApplicationError),
    #[error(transparent)]
    Catalog(#[from] CatalogBindingError),
    #[error("witness row has {actual} words, needs at least {minimum}")]
    RowLength { actual: usize, minimum: usize },
    #[error("a run needs at least one trace row")]
    EmptyTrace,
    #[error("no WASM size holds the program and its run: {limit}; they need {0:?}", limit = unheld_limit(.0))]
    TooLarge(WasmLimits),
    /// The run has more trace rows than one proof of `size` holds. From
    /// `WasmSize::for_run`, `size` holds the program and has the most rows of
    /// the sizes that hold it.
    #[error("the run has {rows} trace rows, but the WASM size {size:?} holds at most {max_rows} rows")]
    RunTooLong {
        rows: usize,
        max_rows: usize,
        size: WasmSize,
    },
    #[error("the trace of {trace} rows does not fit {steps} steps of {rows} rows")]
    Steps {
        trace: usize,
        steps: usize,
        rows: NonZeroUsize,
    },
}

/// The slot plan of `WasmApplication::new`: `batched_slots` of the one-row
/// plan of `plan_ordered_wasm_memory_slots`, so each dependent pair stays in
/// order (`SPEC.md` section 7.6 rule 2). It has `rows` times the one-row
/// slots.
pub fn plan_ordered_slots(rows: NonZeroUsize) -> Result<Vec<Vec<usize>>, CatalogBindingError> {
    let catalog = &build_wasm_relation_layout().auxiliary.memory;
    batched_slots(catalog, &plan_ordered_wasm_memory_slots(catalog).slots, rows)
}

impl WasmApplication {
    /// The column registry of the WASM relation.
    pub fn columns() -> pgl_application::ColumnRegistry {
        crate::witness_layout::range_checked_column_registry()
    }

    /// The batched R1CS memory application.
    pub fn r1cs(&self) -> &R1csApplication<WasmMemoryId> {
        &self.0
    }

    /// The application of `rows` trace rows per step for `geometry`, with one
    /// region for each memory of the catalog and the slot plan of
    /// `plan_ordered_slots`.
    pub fn new(
        geometry: &Geometry,
        regions: Vec<(WasmMemoryId, Region)>,
        rows: NonZeroUsize,
    ) -> Result<Self, WasmApplicationError> {
        Self::with_slots(geometry, regions, rows, &plan_ordered_slots(rows)?)
    }

    /// The application of `rows` trace rows per step for `geometry`,
    /// `regions`, and the slot plan `slots` over the ranks of the batched
    /// catalog (memories, then rows, then ports).
    pub fn with_slots(
        geometry: &Geometry,
        regions: Vec<(WasmMemoryId, Region)>,
        rows: NonZeroUsize,
        slots: &[Vec<usize>],
    ) -> Result<Self, WasmApplicationError> {
        let layout = build_wasm_relation_layout();
        let size = Size {
            geometry: *geometry,
            rows,
            regions,
            slots: slots.to_vec(),
        };
        let mut relation = relation()?;
        let shared = if rows.get() == 1 {
            pgl_application::nebula::SharedColumns::NONE
        } else {
            shared_host::share_host_commitment_inputs(&mut relation)?
        };
        Ok(Self(R1csApplication::with_shared(
            relation,
            &layout.auxiliary.continuity,
            &layout.auxiliary.memory,
            size,
            shared,
        )?))
    }

    /// The program images of a preload, in the application's regions. A
    /// preload in which two memories of one table own the same cell is
    /// `CatalogBindingError::Preload`.
    pub fn program(&self, preload: &WasmMemoryPreload) -> Result<Program, CatalogBindingError> {
        let tables = crate::memory_semantics::table_preload(preload).map_err(|_| CatalogBindingError::Preload)?;
        self.0.program(&tables)
    }

    /// The rank-one rows of one step's relation: the rows of each trace row,
    /// then the continuity rows between neighbor rows.
    pub fn relation_rows(&self) -> usize {
        self.0.relation_rows()
    }

    /// Source-column location in the grouped witness (SPEC.md section 7.6).
    pub fn witness_column(&self, row: usize, column: usize) -> Option<usize> {
        self.0.witness_column(row, column)
    }

    /// Check the step's rank-one rows, including group bindings and row links.
    /// Memory checks belong to the complete Nebula relation (SPEC.md section 7.6).
    pub fn check(&self, z: &[F]) -> Result<(), R1csStepError> {
        self.0.check(z)
    }

    /// The state words that step input `z` ends in: the `_AFTER` columns of
    /// its last row.
    pub fn output_words(&self, z: &[F]) -> Vec<u64> {
        self.0.output_words(z)
    }

    /// The position in the state words of the link whose one-row `_AFTER`
    /// column is `column`.
    pub fn state_position(&self, column: usize) -> Option<usize> {
        self.0.state_position(column)
    }
}

impl Application for WasmApplication {
    type Input = WasmStep;
    type State = WasmStepState;
    type Error = WasmStepError;

    fn width(&self) -> usize {
        self.0.width()
    }

    fn aux(&self) -> usize {
        self.0.aux()
    }

    fn port_count(&self) -> usize {
        self.0.port_count()
    }

    fn words(&self, state: &WasmStepState) -> Vec<u64> {
        state_words(*state)
    }

    fn rows(&self, view: &View) -> Result<Vec<Row>, pgl_application::Error> {
        self.0.rows(view)
    }

    fn step(
        &self,
        state: &WasmStepState,
        input: &WasmStep,
        memory: &Memory,
    ) -> Result<Transition<WasmStepState>, WasmStepError> {
        let transition = self.0.step(&state_words(*state), &input.z, memory)?;
        if transition.next != state_words(input.next) {
            return Err(WasmStepError::Next);
        }
        Ok(Transition {
            next: input.next,
            ports: transition.ports,
            aux: transition.aux,
        })
    }
}

fn relation() -> Result<RowRelation, WasmApplicationError> {
    let r1cs = single_wasm_relation()?.relation;
    let mut terms = vec![[Terms::new(), Terms::new(), Terms::new()]; r1cs.n];
    for (k, matrix) in [&r1cs.a, &r1cs.b, &r1cs.c].into_iter().enumerate() {
        let CcsMatrix::Csc(csc) = matrix else {
            return Err(WasmApplicationError::Matrix);
        };
        for column in 0..csc.ncols() {
            for entry in csc.column_range(column) {
                terms[csc.row_index(entry)][k].push((column, csc.vals()[entry]));
            }
        }
    }
    Ok(RowRelation {
        rows: terms,
        width: r1cs.m,
        one: COL_ONE,
        range_checks: pgl_application::nebula::RangeCheck::from_relation(
            crate::operations::r1cs::operation_circuit()
                .map_err(BatchError::from)?
                .relation()
                .r1cs(),
        ),
    })
}

/// The state words of `state`: the integers of its continuity words, before
/// their reduction to field words. A field of `q` or more keeps a word of `q`
/// or more, which the terminal check of SPEC.md Algorithm 8 refuses, so a
/// claim cannot name a field that differs from the proved word by a multiple
/// of `q` (test `a_state_field_of_q_or_more_has_no_canonical_word`).
pub fn state_words(state: WasmStepState) -> Vec<u64> {
    crate::preprocess::unreduced_continuity_values(state)
}

/// The step inputs of a run of `steps` steps of `rows` trace rows each: the
/// witnesses of the rows of `trace`, then of padding rows, which activate no
/// port and keep the state, cut into `steps` inputs of `rows` rows each. The
/// next state of a step is the state after its last trace row. `rows = 1`
/// gives the one-row witnesses that `WasmLimits::of` takes.
pub fn step_inputs(
    trace: &[WasmVmStep],
    steps: usize,
    rows: NonZeroUsize,
) -> Result<Vec<WasmStep>, WasmApplicationError> {
    if trace.is_empty() {
        return Err(WasmApplicationError::EmptyTrace);
    }
    let capacity = steps
        .checked_mul(rows.get())
        .filter(|capacity| trace.len() <= *capacity)
        .ok_or(WasmApplicationError::Steps {
            trace: trace.len(),
            steps,
            rows,
        })?;
    let batch = build_batched_witness(trace, capacity, 0)?;
    let width = batch.len() / capacity;
    batch
        .chunks(width * rows.get())
        .enumerate()
        .map(|(step, z)| {
            Ok(WasmStep {
                z: if rows.get() == 1 {
                    z.to_vec()
                } else {
                    shared_host::step_witness(width, z)?
                },
                next: trace[((step + 1) * rows.get()).min(trace.len()) - 1].state_after,
            })
        })
        .collect()
}

fn step_inputs_into(
    trace: &[WasmVmStep],
    steps: usize,
    rows: NonZeroUsize,
    batch: &mut Vec<F>,
    witness: &mut Vec<F>,
) -> Result<Vec<WasmStep>, WasmApplicationError> {
    let capacity = steps * rows.get();
    let stored = capacity.min(trace.len() + 1);
    crate::batch::fill_batch(trace, stored, 0, batch)?;
    let width = batch.len() / stored;
    let row = |i: usize| {
        let start = i.min(stored - 1) * width;
        &batch[start..start + width]
    };
    let mut result = Vec::new();
    result.try_reserve_exact(steps).map_err(BatchError::from)?;
    let mut slices = Vec::new();
    for step in 0..steps {
        let first = step * rows.get();
        let end = first + rows.get();
        result.push(WasmStep {
            z: if rows.get() == 1 {
                witness.clear();
                witness.try_reserve_exact(width).map_err(BatchError::from)?;
                witness.extend_from_slice(row(first));
                std::mem::take(witness)
            } else {
                slices.clear();
                slices
                    .try_reserve_exact(rows.get())
                    .map_err(BatchError::from)?;
                slices.extend((first..end).map(row));
                shared_host::pack_rows(&slices, witness)?
            },
            next: trace[end.min(trace.len()) - 1].state_after,
        });
    }
    Ok(result)
}

/// Lean `active`: whether a port with `activation` is active on row `z`.
pub fn is_active(z: &[F], activation: MemoryPortActivation) -> Result<bool, WasmApplicationError> {
    let (column, expected) = match activation {
        MemoryPortActivation::Always => return Ok(true),
        MemoryPortActivation::When(column) => (column, F::ONE),
        MemoryPortActivation::Unless(column) => (column, F::ZERO),
    };
    Ok(*z.get(column).ok_or(WasmApplicationError::RowLength {
        actual: z.len(),
        minimum: column.saturating_add(1),
    })? == expected)
}

fn bits(value: u64) -> usize {
    (u64::BITS - value.leading_zeros()) as usize
}

#[derive(Clone, Copy, Debug)]
enum Dimension {
    Pc,
    Function,
    Event,
    Slot,
    Stack,
    LinearMemory,
    Global,
    CallDepth,
    HostDepth,
    Table,
    TableIndex,
}

impl Dimension {
    const ALL: [Self; 11] = [
        Self::Pc,
        Self::Function,
        Self::Event,
        Self::Slot,
        Self::Stack,
        Self::LinearMemory,
        Self::Global,
        Self::CallDepth,
        Self::HostDepth,
        Self::Table,
        Self::TableIndex,
    ];
}

fn unheld_limit(limits: &WasmLimits) -> String {
    let mut limits = *limits;
    for dimension in Dimension::ALL {
        let needed = *limits.width(dimension);
        let largest = WasmSize::ALL
            .into_iter()
            .map(|size| *size.limits().width(dimension))
            .max()
            .expect("a size");
        if needed > largest {
            return format!("{dimension:?} needs {needed} address bits and the largest size has {largest}");
        }
    }
    "each limit fits a size, but no size holds all of them".into()
}

fn dimensions(id: WasmMemoryId) -> &'static [Dimension] {
    use Dimension as D;
    use WasmMemoryId as M;
    match id {
        M::ProgramHeader
        | M::ProgramBrTableLen
        | M::ProgramLocalIndex
        | M::ProgramGlobalIndex
        | M::ProgramTableDescriptor
        | M::ProgramMemoryOffset
        | M::ProgramI32ConstValue
        | M::ProgramI64ConstValueLo
        | M::ProgramI64ConstValueHi
        | M::ProgramImmediate
        | M::ProgramImmediateHi
        | M::ProgramRefFuncRef
        | M::CallTarget
        | M::PcRom
        | M::FrameSlideRemaining
        | M::FrameSlideDistance => &[D::Pc],
        M::FunctionEntry
        | M::FunctionType
        | M::FunctionCallMetadata
        | M::FunctionLocalCount
        | M::HostEventExportScheduleCount
        | M::HostEventImportScheduleCount
        | M::HostEventBase => &[D::Function],
        M::HostEventSlotDescriptor | M::HostEventSlotPayload => &[D::Event, D::Slot],
        M::Stack => &[D::Stack],
        M::LinearMemory => &[D::LinearMemory],
        M::GlobalLo | M::GlobalHi => &[D::Global],
        M::CallStackReturnPc | M::CallStackCallerFbp | M::CallStackCallerSpBase => &[D::CallDepth],
        M::HostContextRefs | M::HostContextArgsDepth | M::HostContextSp => &[D::HostDepth],
        M::TableSize => &[D::Table],
        M::TableElement => &[D::Table, D::TableIndex],
    }
}

/// The bit width of each address dimension of a WASM program and its run.
/// The region of a memory has, for each address part, the width of its
/// dimension (`WasmLimits::regions`). So a program and its run fit limits
/// when each address part of the preload and of the active ports fits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WasmLimits {
    /// A program counter. A control choice of a branch takes one.
    pub pc: usize,
    /// A function reference, imports included.
    pub function: usize,
    /// A host event of the program: the templates share one run of events.
    pub event: usize,
    /// A slot of one host event.
    pub slot: usize,
    /// A stack cell.
    pub stack: usize,
    /// A word of linear memory.
    pub linear_memory: usize,
    /// A global.
    pub global: usize,
    /// A call-stack frame.
    pub call_depth: usize,
    /// A host-context frame.
    pub host_depth: usize,
    /// A table.
    pub table: usize,
    /// An element of one table.
    pub table_index: usize,
}

impl WasmLimits {
    /// The smallest limits that hold the cells of `preloads` and the address
    /// parts of the active ports of `rows`, the one-row witnesses of
    /// `step_inputs(trace, trace.len(), 1)`.
    pub fn of(preloads: &[&WasmMemoryPreload], rows: &[Vec<F>]) -> Result<Self, WasmApplicationError> {
        let mut limits = Self::default();
        for (id, address, _) in preloads.iter().flat_map(|preload| preload.entries()) {
            limits.hold(id, address.into_iter().map(u64::from));
        }
        for z in rows {
            limits.hold_row(z)?;
        }
        Ok(limits)
    }

    fn hold_row(&mut self, z: &[F]) -> Result<(), WasmApplicationError> {
        if z.len() < crate::RANGE_CHECKED_WITNESS_WIDTH {
            return Err(WasmApplicationError::RowLength {
                actual: z.len(),
                minimum: crate::RANGE_CHECKED_WITNESS_WIDTH,
            });
        }
        for memory in build_wasm_relation_layout().auxiliary.memory.entries() {
            for port in &memory.ports {
                if is_active(z, port.activation)? {
                    self.hold(
                        memory.id,
                        port.address_columns
                            .iter()
                            .map(|column| z[*column].as_canonical_u64()),
                    );
                }
            }
        }
        Ok(())
    }

    /// Whether each width is at least the width of `other`.
    pub fn holds(&self, other: &Self) -> bool {
        let (mut this, mut other) = (*self, *other);
        Dimension::ALL
            .into_iter()
            .all(|dimension| *this.width(dimension) >= *other.width(dimension))
    }

    /// One region for each memory of the catalog, with the widths of its
    /// dimensions (`pack_regions`), and the cells that they take in the ROM
    /// and in the RAM.
    #[allow(clippy::type_complexity)]
    pub fn regions(&self) -> Result<(Vec<(WasmMemoryId, Region)>, [u64; 2]), CatalogBindingError> {
        let mut limits = *self;
        pack_regions(
            build_wasm_relation_layout()
                .auxiliary
                .memory
                .entries()
                .iter()
                .map(|memory| {
                    let widths = dimensions(memory.id)
                        .iter()
                        .map(|dimension| *limits.width(*dimension))
                        .collect();
                    (memory.id, memory.kind, widths)
                }),
        )
    }

    fn hold(&mut self, id: WasmMemoryId, parts: impl IntoIterator<Item = u64>) {
        for (dimension, part) in dimensions(id).iter().zip(parts) {
            let width = self.width(*dimension);
            *width = (*width).max(bits(part));
        }
    }

    fn width(&mut self, dimension: Dimension) -> &mut usize {
        match dimension {
            Dimension::Pc => &mut self.pc,
            Dimension::Function => &mut self.function,
            Dimension::Event => &mut self.event,
            Dimension::Slot => &mut self.slot,
            Dimension::Stack => &mut self.stack,
            Dimension::LinearMemory => &mut self.linear_memory,
            Dimension::Global => &mut self.global,
            Dimension::CallDepth => &mut self.call_depth,
            Dimension::HostDepth => &mut self.host_depth,
            Dimension::Table => &mut self.table,
            Dimension::TableIndex => &mut self.table_index,
        }
    }
}

/// Fixed WASM capture profiles. `for_run` chooses the smallest profile
/// covering both the program's memory limits and the number of trace rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WasmSize {
    Micro,
    Small,
    Medium,
    Large,
}

impl WasmSize {
    pub const ALL: [Self; 4] = [Self::Micro, Self::Small, Self::Medium, Self::Large];

    /// DR-038, `v1LargeWasmSchedule`.
    fn shape(self) -> (usize, usize, usize, usize, usize) {
        match self {
            Self::Micro => (11, 8, 800, 1, 30),
            Self::Small => (13, 10, 512, 1, 19),
            Self::Medium => (13, 11, 498, 1, 32),
            Self::Large => (14, 12, 498, 1, 32),
        }
    }

    fn ram_log2(self) -> usize {
        self.shape().1
    }

    /// The limits of the programs and runs that the size holds. Each memory
    /// family gets a fixed part of its space: in the RAM, half for linear
    /// memory and a quarter for the stack.
    pub fn limits(self) -> WasmLimits {
        let (pc, function, event, stack, linear_memory, global, call_depth, host_depth, table_index) = match self {
            Self::Micro => (8, 5, 3, 6, 7, 2, 2, 2, 2),
            Self::Small => (8, 6, 7, 8, 9, 5, 4, 4, 4),
            Self::Medium => (9, 6, 7, 9, 10, 6, 5, 4, 5),
            Self::Large => (10, 7, 8, 10, 11, 7, 6, 4, 6),
        };
        WasmLimits {
            pc,
            function,
            event,
            slot: 3,
            stack,
            linear_memory,
            global,
            call_depth,
            host_depth,
            table: 1,
            table_index,
        }
    }

    /// The trace rows of one step.
    pub fn rows(self) -> NonZeroUsize {
        NonZeroUsize::new(self.shape().2).expect("a step has rows")
    }

    pub fn geometry(self) -> Geometry {
        let (log2, _, _, n, s_max) = self.shape();
        Geometry::new(
            log2,
            self.ram_log2(),
            plan_ordered_slots(self.rows())
                .expect("fixed WASM slot plan")
                .len(),
            n,
            s_max,
        )
        .expect("each WASM size keeps SPEC.md section 7.1")
    }

    /// The application of the size: its regions (`WasmLimits::regions`) and
    /// the slot plan of `plan_ordered_slots`.
    pub fn application(self) -> Result<WasmApplication, WasmApplicationError> {
        WasmApplication::new(&self.geometry(), self.limits().regions()?.0, self.rows())
    }

    /// The trace rows of one segment.
    pub fn segment_rows(self) -> usize {
        let (_, _, rows, n, _) = self.shape();
        rows * n
    }

    /// The most trace rows of one run.
    pub fn max_rows(self) -> usize {
        self.segment_rows() * self.shape().4
    }

    /// The smallest size whose limits hold `limits` and whose runs hold
    /// `rows` trace rows.
    pub fn smallest(limits: &WasmLimits, rows: usize) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|size| size.limits().holds(limits) && rows <= size.max_rows())
    }

    /// The smallest size that holds the program of `preload` and its run
    /// `trace`.
    pub fn for_run(preload: &WasmMemoryPreload, trace: &[WasmVmStep]) -> Result<Self, WasmApplicationError> {
        if trace.is_empty() {
            return Err(WasmApplicationError::EmptyTrace);
        }
        let mut limits = WasmLimits::of(&[preload], &[])?;
        for row in trace {
            limits.hold_row(&build_batched_witness(std::slice::from_ref(row), 1, 0)?)?;
        }
        Self::smallest(&limits, trace.len()).ok_or_else(|| {
            let holds_program = Self::ALL
                .into_iter()
                .filter(|size| size.limits().holds(&limits));
            match holds_program.max_by_key(|size| size.max_rows()) {
                Some(size) => WasmApplicationError::RunTooLong {
                    rows: trace.len(),
                    max_rows: size.max_rows(),
                    size,
                },
                None => WasmApplicationError::TooLarge(limits),
            }
        })
    }

    /// The step inputs of each segment of the run `trace` in this size: the
    /// fewest segments, padded as `step_inputs` pads. The iterator builds the
    /// witnesses of a segment when it yields that segment.
    pub fn segments(
        self,
        trace: &[WasmVmStep],
    ) -> Result<impl Iterator<Item = Result<Vec<WasmStep>, WasmApplicationError>> + '_, WasmApplicationError> {
        let (_, _, _, n, _) = self.shape();
        Ok(self
            .checked_segments(trace)?
            .map(move |segment| step_inputs(segment, n, self.rows())))
    }

    /// Build the same segments as `segments`, reusing storage for private words.
    /// Validation errors leave both buffers unchanged. On success the iterator
    /// takes the witness allocation for the first step and reuses the batch until
    /// dropped. Per-segment construction errors are yielded by the iterator.
    pub fn segments_into<'a>(
        self,
        trace: &'a [WasmVmStep],
        batch: &'a mut Vec<F>,
        witness: &mut Vec<F>,
    ) -> Result<impl Iterator<Item = Result<Vec<WasmStep>, WasmApplicationError>> + 'a + use<'a>, WasmApplicationError>
    {
        let (_, _, _, n, _) = self.shape();
        let segments = self.checked_segments(trace)?;
        let mut witness = std::mem::take(witness);
        Ok(segments.map(move |segment| {
            let result = step_inputs_into(segment, n, self.rows(), batch, &mut witness);
            batch.fill(F::ZERO);
            std::hint::black_box(batch.as_mut_slice());
            batch.clear();
            result
        }))
    }

    fn checked_segments(
        self,
        trace: &[WasmVmStep],
    ) -> Result<std::slice::Chunks<'_, WasmVmStep>, WasmApplicationError> {
        if trace.is_empty() {
            return Err(WasmApplicationError::EmptyTrace);
        }
        if trace.len() > self.max_rows() {
            return Err(WasmApplicationError::RunTooLong {
                rows: trace.len(),
                max_rows: self.max_rows(),
                size: self,
            });
        }
        Ok(trace.chunks(self.segment_rows()))
    }
}
