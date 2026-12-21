//! Convert [`pgl_application`] circuits and executions into the live prover's inputs.
//!
//! [`template`] is the trusted relation that [`RunProver::load`] and [`RunVerifier::load`] take.
//! [`run_start`] is the public start that both sides supply. [`RunFold::push_steps`] takes the
//! steps of a [`pgl_application::nebula::Run`], and [`canonical_state`] its final state.
//! [`CreateContext::prove_executions`] proves several complete [`Execution`]s in one argument.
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

use super::{
    CreateContext, CreateVerifier, Fq, LiveError, LiveProof, MemoryGeometry, OpSlot, ProverCircuit,
    Registered, RunClaim, RunStart, check_joint_kind, verify_lane_ivc_compressed,
};
use crate::{Form, R1csRow, Run, Statement, TransactionReject};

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

impl CreateContext {
    /// Prove `wasm`, in the given order, and then `interleaving` in one compressed argument.
    /// Every execution must be public: proving accesses memory by its data, and each claim opens
    /// the final RAM. Returns an error before folding if a program has no loaded circuit, a layout
    /// differs from its circuit or the runs exceed one argument's capacity.
    pub fn prove_executions(
        &self,
        wasm: Vec<Execution>,
        interleaving: Execution,
    ) -> Result<LiveProof, LiveError> {
        let wasm = wasm
            .into_iter()
            .map(|execution| {
                let RunStart { geometry, rom, .. } = &execution.start;
                self.wasm[self.verifier.wasm_index(geometry, rom)?].run(execution)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let interleaving = self.interleaving.run(interleaving)?;
        self.prove_runs(&wasm.iter().collect::<Vec<_>>(), &interleaving, false)
    }
}

impl ProverCircuit {
    fn run(&self, Execution { start, steps }: Execution) -> Result<Run, LiveError> {
        let app_in = self.app_in.start as usize..self.app_in.end as usize;
        if steps
            .first()
            .is_some_and(|step| step.values.get(app_in) != Some(start.initial.as_slice()))
        {
            return Err(LiveError::Input(
                "the first step differs from the run's initial state",
            ));
        }
        let (steps, ops): (Vec<_>, Vec<_>) = steps
            .into_iter()
            .map(|step| {
                let ops = step
                    .ops
                    .into_iter()
                    .map(op_slot)
                    .collect::<Result<_, _>>()?;
                Ok((step.values, ops))
            })
            .collect::<Result<Vec<_>, LiveError>>()?
            .into_iter()
            .unzip();
        Ok(Run {
            name: String::new(),
            circuit_rows: 0,
            variables: self.variables,
            rows: Vec::new(),
            app_in: self.app_in.clone(),
            app_out: self.app_out.clone(),
            app_aux: 0..0,
            op_slots: 0..0,
            state: Vec::new(),
            declared_boolean: Vec::new(),
            statement: Statement {
                steps: steps.len() as u64,
                final_ts: 0,
                final_root: [Fq::ZERO; 4],
            },
            steps,
            geometry: start.geometry,
            op_words: 0,
            op_fields: [0; 8],
            ops,
            rom: start.rom,
            ram: start.ram,
        })
    }
}

impl CreateVerifier {
    /// Check one argument of [`CreateContext::prove_executions`] against the authenticated starts,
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
        if claims.len() != wasm.len() + 1 {
            return Err(LiveError::Input(
                "the claim count differs from the number of runs",
            ));
        }
        let runs = wasm
            .iter()
            .map(|start| {
                let index = self.wasm_index(&start.geometry, &start.rom)?;
                Ok((&self.wasm[index], start))
            })
            .chain([Ok((&self.interleaving, interleaving))])
            .zip(claims)
            .map(|(run, claim)| {
                let (circuit, start) = run?;
                circuit.register(start, claim)
            })
            .collect::<Result<Vec<_>, LiveError>>()?;
        check_joint_kind(claims.iter().map(|claim| claim.steps), joint)?;
        let statements: Vec<_> = runs.iter().map(Registered::statement).collect();
        verify_lane_ivc_compressed(&self.pinned, &statements, joint)
            .map_err(|reject| LiveError::Transaction(TransactionReject::Proof(reject)))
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
