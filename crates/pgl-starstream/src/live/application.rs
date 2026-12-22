//! Convert [`pgl_application`] circuits and executions into the live prover's inputs.
//!
//! [`template`] is the trusted relation that [`RunProver::load`] and [`RunVerifier::load`] take.
//! [`run_start`] is the public start that both sides supply. [`RunFold::push_steps`] takes the
//! steps of a [`pgl_application::nebula::Run`], and [`canonical_state`] its final state.
//! [`super::CreateContext::prove_executions`] proves several complete [`Execution`]s in one argument.
//!
//! Ported from Starstream at commit `228a86e6`,
//! `starstream-interleaving-prover/src/batch/proving/capture_inputs.rs`.
//!
//! [`RunProver::load`]: super::RunProver::load
//! [`RunVerifier::load`]: super::RunVerifier::load
//! [`RunFold::push_steps`]: super::RunFold::push_steps

use std::ops::Range;

use pgl_application::ColumnRegistry;
use pgl_application::application::Affine;
use pgl_application::nebula::{Application, Geometry, Program, R1csApplication, live};

use super::{CreateVerifier, Fq, LiveError, MemoryGeometry, OpSlot, RunClaim, RunStart};
use crate::{Form, R1csRow, Run, Statement};

/// The relation, witness layout, memory geometry and ROM of `application` on `program`, without
/// steps. Supply the R1CS and the column registry of `application`. A verifier must build all
/// four arguments itself. Returns an error if the application is for another geometry or a
/// column does not fit in 32 bits.
pub fn template<A: Application, Id: Clone + Eq>(
    program: &Program,
    application: &A,
    r1cs: &R1csApplication<Id>,
    columns: &ColumnRegistry,
) -> Result<Run, LiveError> {
    let circuit = live::circuit(program.geometry(), application, r1cs, columns)
        .map_err(|pgl_application::Error::Circuit(reason)| LiveError::Input(reason))?;
    let rows = circuit
        .rows
        .iter()
        .map(|[a, b, c]| {
            Ok(R1csRow {
                a: form(a)?,
                b: form(b)?,
                c: form(c)?,
            })
        })
        .collect::<Result<Vec<_>, LiveError>>()?;
    let (rom, _) = live::program_images(program);
    Ok(Run {
        name: String::new(),
        circuit_rows: rows.len(),
        variables: circuit.variables,
        rows,
        app_in: column_range(circuit.app_in)?,
        app_out: column_range(circuit.app_out)?,
        app_aux: column_range(circuit.app_aux)?,
        op_slots: column_range(circuit.op_slots)?,
        state: circuit.state,
        declared_boolean: circuit.declared_boolean,
        steps: Vec::new(),
        geometry: geometry(program.geometry()),
        op_words: circuit.op_words,
        op_fields: circuit.op_fields,
        ops: Vec::new(),
        rom: rom.to_vec(),
        ram: Vec::new(),
        statement: Statement {
            steps: 0,
            final_ts: 0,
            final_root: [Fq::ZERO; 4],
        },
    })
}

/// The start of a run of `program` from the application state `initial`. Returns an error if a
/// state word is not below `q`.
pub fn run_start(program: &Program, initial: &[u64]) -> Result<RunStart, LiveError> {
    let (rom, ram) = live::program_images(program);
    Ok(RunStart {
        geometry: geometry(program.geometry()),
        rom: rom.to_vec(),
        ram: ram.to_vec(),
        initial: canonical_state(initial)?,
    })
}

/// The field elements of an application's state words. Returns an error if a word is not below
/// `q`.
pub fn canonical_state(words: &[u64]) -> Result<Vec<Fq>, LiveError> {
    words
        .iter()
        .map(|&word| Fq::from_canonical(word))
        .collect::<Option<_>>()
        .ok_or(LiveError::Input("noncanonical application state word"))
}

/// A complete run of a circuit: its public start and every step that
/// [`pgl_application::nebula::Run::steps`] returned, in order.
pub struct Execution {
    pub start: RunStart,
    pub steps: Vec<live::Step>,
}

impl CreateVerifier {
    /// Check one argument of [`super::CreateContext::prove_executions`] against the authenticated starts,
    /// with one claim per WASM run and the interleaving's claim last. It binds the runs' number,
    /// order, programs, starts, step counts, final states and final RAM (DR-038,
    /// `v1JointLiveSound` under its assumptions).
    ///
    /// It checks no rule across the runs. The caller must check that:
    /// - each WASM run belongs to a different coroutine of the transaction;
    /// - each WASM run's final state is terminal and not trapped;
    /// - the interleaving starts at the verifier's own initial state;
    /// - the interleaving's final state is a finished transaction;
    /// - the interleaving's final IO words equal the transaction's commitment.
    ///
    /// [`crate::transaction`] lists these checks, and [`CreateVerifier::verify`] makes them for a
    /// create.
    ///
    /// The step counts come from `claims`, and no registered schedule fixes them. `TRUST.md`
    /// states what this leaves to the caller.
    pub fn verify_executions(
        &self,
        wasm: &[RunStart],
        interleaving: &RunStart,
        claims: &[RunClaim],
        joint: &[u8],
    ) -> Result<(), LiveError> {
        let runs = self.register_runs(wasm.iter(), interleaving, claims)?;
        self.verify_joint(&runs, joint)
    }
}

pub(super) fn op_slot(
    [pad, is_write, is_ram, addr, vr, vw, rt, _]: [u64; 8],
) -> Result<OpSlot, LiveError> {
    let flag = |word| match word {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(LiveError::Input("operation flag is not a bit")),
    };
    Ok(OpSlot {
        pad: flag(pad)?,
        is_write: flag(is_write)?,
        is_ram: flag(is_ram)?,
        addr,
        vr,
        vw,
        rt,
    })
}

fn geometry(geometry: &Geometry) -> MemoryGeometry {
    let &Geometry {
        r,
        mu,
        w_ts,
        b_ops,
        b_scan,
        n,
        s_max,
    } = geometry;
    MemoryGeometry {
        r,
        mu,
        w_ts,
        b_ops,
        b_scan,
        n,
        s_max,
    }
}

fn form(affine: &Affine) -> Result<Form, LiveError> {
    let terms = affine
        .terms()
        .iter()
        .map(|&(variable, coefficient)| Ok((column(variable.index())?, coefficient)))
        .collect::<Result<_, LiveError>>()?;
    Ok(Form::new(terms, affine.constant_term()))
}

fn column_range(range: Range<usize>) -> Result<Range<u32>, LiveError> {
    Ok(column(range.start)?..column(range.end)?)
}

fn column(index: usize) -> Result<u32, LiveError> {
    u32::try_from(index).map_err(|_| LiveError::Input("application column exceeds 32 bits"))
}

#[cfg(test)]
#[path = "../../tests/unit/application.rs"]
mod tests;
