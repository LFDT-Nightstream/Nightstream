//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/nightstream/src/nebula/{live,segment}.rs`
//! (Apache-2.0; see `NOTICE`).
//! SPEC.md sections, Lean names and paths in this file are that repository's at that commit.

use std::ops::Range;

use crate::FieldOps;
use crate::F;
use crate::{ColumnRegistry, ColumnWidth};

use super::app::{Application, Memory, Transition};
use super::rows::{Sym, View};
use super::words::Layout;
use super::{Geometry, Program, R1csApplication};
use crate::application::{private_variables, Affine};

/// Application rows and their positions in a Nebula invocation.
pub struct Circuit {
    pub rows: Vec<[Affine; 3]>,
    pub variables: usize,
    pub app_in: Range<usize>,
    pub app_out: Range<usize>,
    pub app_aux: Range<usize>,
    pub op_slots: Range<usize>,
    pub op_words: usize,
    pub op_fields: [usize; 8],
    pub state: Vec<String>,
    pub declared_boolean: Vec<bool>,
}

/// Extract the application rows and witness layout for a trusted application definition.
/// Supply its R1CS and column registry. Invalid geometry, incompatible dimensions,
/// and rows that need generated variables return a circuit error.
pub fn circuit<A: Application, Id: Clone + Eq>(
    geometry: &Geometry,
    app: &A,
    r1cs: &R1csApplication<Id>,
    columns: &ColumnRegistry,
) -> Result<Circuit, crate::Error> {
    if !geometry.is_valid() {
        return Err(crate::Error::Circuit("the memory geometry breaks SPEC.md section 7.1"));
    }
    super::check_port_count(geometry, app)?;
    if app.width() != r1cs.width() || app.aux() != r1cs.aux() || app.port_count() != r1cs.port_count() {
        return Err(crate::Error::Circuit(
            "live: R1CS dimensions differ from the application",
        ));
    }
    let rows = application_rows(geometry, app)?;
    let layout = Layout::new(geometry, app.width(), app.aux());
    let variables = layout.count();
    let range = |start, len| start..start + len;
    let app_in = range(layout.app_in(0), app.width());
    let app_out = range(layout.app_out(0), app.width());
    let app_aux = range(layout.aux(0), app.aux());
    let op_words = layout.op(1, 0) - layout.op(0, 0);
    let op_slots = range(layout.op(0, 0), geometry.b_ops * op_words);
    let op_fields = [
        0,
        1,
        2,
        layout.op_addr(0),
        layout.op_vr(0),
        layout.op_vw(0),
        layout.op_rt(0),
        layout.op_diff(0),
    ];
    let mut state = Vec::with_capacity(r1cs.links().len());
    for &(_, column) in r1cs.links() {
        let family = columns
            .family_for_column(column)
            .ok_or(crate::Error::Circuit("live: state column has no family"))?;
        let name = family
            .name
            .strip_suffix("_BEFORE")
            .ok_or(crate::Error::Circuit("live: state column name has no BEFORE suffix"))?;
        state.push(if family.len > 1 {
            format!("{name}[{}]", column - family.start)
        } else {
            name.to_owned()
        });
    }
    let mut declared_boolean = vec![false; variables];
    let mut boolean_columns = vec![false; columns.column_count()];
    for family in columns.families() {
        if family.width == ColumnWidth::Boolean {
            boolean_columns[family.start..family.end()].fill(true);
        }
    }
    let mut seen = vec![false; app.aux()];
    for t in 0..r1cs.trace_rows() {
        let mut c = 0;
        while let Some(k) = r1cs.witness_column(t, c) {
            if !seen[k] {
                seen[k] = true;
                declared_boolean[app_aux.start + k] = boolean_columns.get(c).copied().unwrap_or(false);
            }
            c += 1;
        }
    }
    Ok(Circuit {
        rows,
        variables,
        app_in,
        app_out,
        app_aux,
        op_slots,
        op_words,
        op_fields,
        state,
        declared_boolean,
    })
}

pub(super) fn application_rows<A: Application>(geometry: &Geometry, app: &A) -> Result<Vec<[Affine; 3]>, crate::Error> {
    let layout = Layout::new(geometry, app.width(), app.aux());
    let wires = private_variables(layout.count());
    let sym = Sym::new(geometry, layout, &wires);
    app.rows(&View::new(&sym))?
        .into_iter()
        .map(|row| {
            let (a, b, c) = row
                .sides()
                .ok_or(crate::Error::Circuit("live: application row needs generated variables"))?;
            Ok([a, b, c])
        })
        .collect()
}

/// The program images in ROM and RAM order.
pub fn program_images(program: &Program) -> (&[u32], &[u32]) {
    (&program.rom, &program.ram)
}

/// Application witness indexed by `Circuit` and one decoded record per port.
/// Each record holds pad, write, RAM, address, read value, written value,
/// previous timestamp and the number of intervening accesses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Step {
    pub values: Vec<F>,
    pub ops: Vec<[u64; 8]>,
}

#[derive(Debug, thiserror::Error)]
pub enum RunError {
    #[error("the run exceeds the geometry's step capacity")]
    StepCount,
    #[error("the application has no step: {0}")]
    Application(Box<dyn std::error::Error + Send + Sync>),
    #[error("an application step needs B_ops ports, `width` state words, and `aux` private words")]
    Shape,
    #[error("a port access is not valid or reads another value than its cell holds")]
    Access,
    #[error("a timestamp reaches 2^W_ts")]
    Timestamp,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Cell {
    pub value: u64,
    pub stamp: u64,
}

/// SPEC.md section 7.2.
pub(crate) fn initial_memory(rom: &[u32], ram: &[u32]) -> Vec<Cell> {
    rom.iter()
        .chain(ram)
        .map(|word| Cell {
            value: u64::from(*word),
            stamp: 0,
        })
        .collect()
}

/// An incremental native run over one program's memory.
#[derive(Clone, Debug)]
pub struct Run<A: Application> {
    app: A,
    geometry: Geometry,
    layout: Layout,
    state: A::State,
    memory: Vec<Cell>,
    timestamp: u64,
    remaining: usize,
}

impl<A: Application> Run<A> {
    /// Start a run from the program images and initial state.
    pub fn new(app: A, program: &Program, initial: A::State) -> Self {
        let geometry = program.geometry;
        Self {
            layout: Layout::new(&geometry, app.width(), app.aux()),
            geometry,
            app,
            state: initial,
            memory: initial_memory(&program.rom, &program.ram),
            timestamp: 0,
            remaining: geometry.n * geometry.s_max,
        }
    }

    /// Application state after the last successful batch.
    pub fn state(&self) -> &A::State {
        &self.state
    }

    /// Number of active memory accesses so far.
    pub fn timestamp(&self) -> u64 {
        self.timestamp
    }

    /// Execute consecutive inputs in order. On a capacity, application, shape
    /// or memory error, leave the run at the start of this batch.
    pub fn steps(&mut self, inputs: &[A::Input]) -> Result<Vec<Step>, RunError> {
        self.collect_steps(inputs.iter(), None, A::step)
    }

    /// Execute owned inputs with the application's step function. It must perform
    /// the same checks as `Application::step`. On success with nonempty inputs,
    /// `scratch` receives the last private witness. On error the run and scratch
    /// remain unchanged, and the owned inputs are consumed.
    pub fn steps_with(
        &mut self,
        inputs: Vec<A::Input>,
        scratch: &mut Vec<F>,
        step: impl FnMut(&A, &A::State, A::Input, &Memory) -> Result<Transition<A::State>, A::Error>,
    ) -> Result<Vec<Step>, RunError> {
        self.collect_steps(inputs.into_iter(), Some(scratch), step)
    }

    fn collect_steps<I>(
        &mut self,
        inputs: impl ExactSizeIterator<Item = I>,
        mut scratch: Option<&mut Vec<F>>,
        mut step: impl FnMut(&A, &A::State, I, &Memory) -> Result<Transition<A::State>, A::Error>,
    ) -> Result<Vec<Step>, RunError> {
        let count = inputs.len();
        if count > self.remaining {
            return Err(RunError::StepCount);
        }
        let mut memory = self.memory.clone();
        let mut state = self.state.clone();
        let mut timestamp = self.timestamp;
        let mut steps = Vec::with_capacity(count);
        for (index, input) in inputs.enumerate() {
            let transition = step(&self.app, &state, input, &Memory::new(&self.geometry, &memory))
                .map_err(|error| RunError::Application(Box::new(error)))?;
            let recycle = if index + 1 == count { scratch.take() } else { None };
            let (step, next) = self.execute(&state, &mut memory, &mut timestamp, transition, recycle)?;
            steps.push(step);
            state = next;
        }
        self.memory = memory;
        self.state = state;
        self.timestamp = timestamp;
        self.remaining -= count;
        Ok(steps)
    }

    /// Lean `access`.
    fn execute(
        &self,
        state: &A::State,
        memory: &mut [Cell],
        ts: &mut u64,
        transition: Transition<A::State>,
        recycle: Option<&mut Vec<F>>,
    ) -> Result<(Step, A::State), RunError> {
        let geometry = &self.geometry;
        let (words_in, words_out) = (self.app.words(state), self.app.words(&transition.next));
        let width = self.layout.width();
        if transition.ports.len() != geometry.b_ops
            || words_in.len() != width
            || words_out.len() != width
            || transition.aux.len() != self.app.aux()
        {
            return Err(RunError::Shape);
        }

        let mut values = Vec::with_capacity(self.layout.count());
        let mut ops = Vec::with_capacity(geometry.b_ops);
        for port in transition.ports {
            let record = if let Some(access) = port {
                if !access.valid(geometry) {
                    return Err(RunError::Access);
                }
                let cell = &mut memory[access.global_index(geometry)];
                if cell.value != access.vr {
                    return Err(RunError::Access);
                }
                let previous = cell.stamp;
                let intervening = *ts - previous;
                *ts += 1;
                if *ts >= 1 << geometry.w_ts {
                    return Err(RunError::Timestamp);
                }
                *cell = Cell {
                    value: access.vw,
                    stamp: *ts,
                };
                [
                    0,
                    u64::from(access.is_write),
                    u64::from(access.is_ram),
                    access.addr,
                    access.vr,
                    access.vw,
                    previous,
                    intervening,
                ]
            } else {
                [1, 0, 0, 0, 0, 0, 0, 0]
            };
            let widths = [1, 1, 1, geometry.addr_width(), 32, 32, geometry.w_ts, geometry.w_ts];
            for (value, width) in record.into_iter().zip(widths) {
                values.extend((0..width).map(|k| F::from_u64((value >> k) & 1)));
            }
            ops.push(record);
        }
        values.extend(words_in.into_iter().chain(words_out).map(F::from_u64));
        values.extend_from_slice(&transition.aux);
        if let Some(scratch) = recycle {
            *scratch = transition.aux;
        }
        Ok((Step { values, ops }, transition.next))
    }
}
