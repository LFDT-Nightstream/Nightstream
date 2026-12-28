//! Prove and verify ordered executions with DR-041. Each execution supplies its own
//! initial memory and application state and commits to its terminal RAM.

pub mod application;
mod packages;
mod prove;
mod verify;

pub use prove::{CapturedTransaction, Transaction, TransactionRun};
pub use verify::Statement;

use std::collections::BTreeSet;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use protogalattice::compress::CompressError;
use protogalattice::{
    AssemblyError, IvcError, JointMemoryError, JointMemoryShape, MemoryOperation, PackageError,
    joint,
};

pub use protogalattice::{Fq, MemoryGeometry, OpSlot};

use crate::convert::joint::JointBlock;
use crate::transaction::{Boundaries, check_boundaries};
use crate::{ConvertError, Coroutine, Run, TransactionReject, TransactionStatement};

const SEED: [u8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31,
];

#[derive(Debug)]
pub enum LiveError {
    PackageFile(PathBuf, String),
    Metadata(&'static str),
    Package(PackageError),
    Convert(ConvertError),
    Assembly(AssemblyError),
    Input(&'static str),
    Joint(JointMemoryError),
    Ivc(IvcError),
    Compression(CompressError),
    Transaction(TransactionReject),
}

impl std::fmt::Display for LiveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PackageFile(path, error) => write!(f, "{}: {error}", path.display()),
            Self::Metadata(field) => write!(f, "invalid package field {field}"),
            Self::Input(reason) => f.write_str(reason),
            other => write!(f, "{other:?}"),
        }
    }
}

impl std::error::Error for LiveError {}

impl LiveError {
    pub(crate) fn joint(error: joint::Error) -> Self {
        match error {
            joint::Error::Memory(err) => Self::Joint(err),
            joint::Error::Assembly(err) => Self::Assembly(err),
            joint::Error::Input(reason) => Self::Input(reason),
            joint::Error::Compression(err) => Self::Compression(err),
            joint::Error::Verification(err) => Self::Transaction(TransactionReject::Proof(err)),
            joint::Error::Encoding(_) => {
                Self::Input("compression kind differs from the joint step counts")
            }
            joint::Error::Ivc(err) => Self::Ivc(err),
            joint::Error::Failed => Self::Input("a previous fold failed"),
        }
    }
}

/// The verifier supplies this independently for each program, in transaction order.
#[derive(Clone, Debug)]
pub struct RunStart {
    pub geometry: MemoryGeometry,
    pub rom: Vec<u32>,
    pub ram: Vec<u32>,
    pub initial: Vec<Fq>,
}

/// Terminal application state and RAM commitment for one lane of one execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunClaim {
    pub steps: u32,
    pub final_state: Vec<Fq>,
    pub memory: [Fq; 4],
}

#[derive(Clone, Debug, Default)]
pub struct RunTimings {
    pub witness: Duration,
    pub ivc: Duration,
}

#[derive(Clone, Debug, Default)]
pub struct SetupTimings {
    pub packages: Duration,
    pub wasm: Duration,
    pub interleaving: Duration,
    pub compression_key: Duration,
}

#[derive(Clone, Debug, Default)]
pub struct ProveTimings {
    pub runs: Vec<RunTimings>,
    pub joint: Duration,
}

#[derive(Clone, Debug, Default)]
pub struct VerifyTimings {
    pub joint: Duration,
}

/// One joint argument and its claims in transaction order, WASM runs before interleaving.
#[derive(Clone, Debug)]
pub struct TransactionProof {
    pub joint: Vec<u8>,
    pub runs: Vec<RunClaim>,
    pub timings: ProveTimings,
}

struct Program {
    geometry: MemoryGeometry,
    names: Vec<String>,
}

struct WitnessLayout {
    inputs: Vec<u32>,
    variables: usize,
    app_in: Range<u32>,
    app_out: Range<u32>,
    app_aux: Range<u32>,
    op_slots: Range<u32>,
}

/// Verifier keys for the trusted WASM and interleaving applications.
pub struct TransactionVerifier {
    inner: joint::Verifier,
    programs: Vec<Program>,
}

/// Prover and verifier setups shared across transactions using the same applications.
pub struct TransactionProver {
    inner: joint::Prover,
    verifier: TransactionVerifier,
    layouts: Vec<WitnessLayout>,
    timings: SetupTimings,
}

struct Templates {
    setup: joint::Setup,
    circuits: Vec<joint::Circuit>,
    programs: Vec<Program>,
    layouts: Vec<WitnessLayout>,
    timings: SetupTimings,
}

impl Templates {
    fn load(fprime_dir: &Path, wasm: &[&Run], il_template: &Run) -> Result<Self, LiveError> {
        let start = Instant::now();
        let setup = joint::Setup::new(packages::fprime(fprime_dir)?, SEED);
        let mut timings = SetupTimings {
            packages: start.elapsed(),
            ..Default::default()
        };
        let mut circuits = Vec::with_capacity(wasm.len() + 1);
        let mut programs = Vec::with_capacity(wasm.len() + 1);
        let mut layouts = Vec::with_capacity(wasm.len() + 1);
        for (index, template) in wasm.iter().copied().chain([il_template]).enumerate() {
            let start = Instant::now();
            if index < wasm.len()
                && wasm[..index]
                    .iter()
                    .any(|prior| prior.geometry == template.geometry && prior.rom == template.rom)
            {
                return Err(LiveError::Input(
                    "duplicate WASM program image and geometry",
                ));
            }
            let JointBlock { circuit, inputs } = JointBlock::new(template)?;
            circuits.push(circuit);
            programs.push(Program {
                geometry: template.geometry,
                names: template.state.clone(),
            });
            layouts.push(WitnessLayout {
                inputs,
                variables: template.variables,
                app_in: template.app_in.clone(),
                app_out: template.app_out.clone(),
                app_aux: template.app_aux.clone(),
                op_slots: template.op_slots.clone(),
            });
            if index == wasm.len() {
                timings.interleaving = start.elapsed();
            } else {
                timings.wasm += start.elapsed();
            }
        }
        Ok(Self {
            setup,
            circuits,
            programs,
            layouts,
            timings,
        })
    }
}

impl TransactionProver {
    /// Load DR-041 prover and verifier keys from trusted WASM and interleaving templates.
    /// Supply the application's relation, layout, names and padded ROM. Register each
    /// WASM geometry and padded ROM pair once. Invalid templates, duplicates or
    /// incompatible keys return an error.
    ///
    /// Each push supplies one complete execution in the same lane order and programs.
    /// Claims are grouped by execution, with interleaving last.
    pub fn load(fprime_dir: &Path, wasm: &[&Run], il_template: &Run) -> Result<Self, LiveError> {
        let Templates {
            setup,
            circuits,
            programs,
            layouts,
            mut timings,
        } = Templates::load(fprime_dir, wasm, il_template)?;
        let start = Instant::now();
        let inner = joint::Prover::load(&setup, circuits).map_err(LiveError::joint)?;
        timings.compression_key = inner.compression_key_time();
        timings.packages += start.elapsed().saturating_sub(timings.compression_key);
        let verifier = TransactionVerifier {
            inner: inner.verifier().clone(),
            programs,
        };
        Ok(Self {
            inner,
            verifier,
            layouts,
            timings,
        })
    }

    /// Prepare the canonical CPU commitment key within one total byte budget. All WASM
    /// geometries and interleaving share the prefix, up to their largest live column count.
    /// Returns the retained payload bytes. Pass zero to release the prefix.
    pub fn prepare_commitment_key(&mut self, byte_budget: usize) -> usize {
        self.inner.prepare_commitment_key(byte_budget)
    }

    /// Reserve the budget for the first operation that needs the shared NTT evaluation prefix.
    pub fn defer_commitment_key(&mut self, byte_budget: usize) {
        self.inner.defer_commitment_key(byte_budget);
    }

    /// Currently retained NTT-evaluation payload bytes, shared by all attached geometries.
    pub fn prepared_commitment_key_bytes(&self) -> usize {
        self.inner.prepared_commitment_key_bytes()
    }

    /// One entry for each WASM circuit that uses the shared public polynomial, in load order.
    pub fn shared_wasm_key_coverage(&self) -> Vec<protogalattice::SharedKeyCoverage> {
        (0..self.verifier.interleaving())
            .filter_map(|index| self.inner.shared_key_coverage(index))
            .collect()
    }

    /// The interleaving geometry's coverage of the same public key.
    pub fn shared_interleaving_key_coverage(&self) -> Option<protogalattice::SharedKeyCoverage> {
        self.inner.shared_key_coverage(self.verifier.interleaving())
    }

    pub fn setup_timings(&self) -> &SetupTimings {
        &self.timings
    }

    pub fn verifier(&self) -> &TransactionVerifier {
        &self.verifier
    }
}

fn operation(g: MemoryGeometry, slot: &OpSlot) -> Result<MemoryOperation, LiveError> {
    if slot.pad {
        return Ok(MemoryOperation::Pad);
    }
    let local =
        usize::try_from(slot.addr).map_err(|_| LiveError::Input("invalid memory address"))?;
    let limit = if slot.is_ram { g.mu } else { g.r };
    if local >= 1 << limit {
        return Err(LiveError::Input("operation address exceeds its bank"));
    }
    let address = if slot.is_ram {
        (1 << g.r) + local
    } else {
        local
    };
    if slot.is_write {
        if !slot.is_ram {
            return Err(LiveError::Input("store to ROM"));
        }
        let value =
            u32::try_from(slot.vw).map_err(|_| LiveError::Input("store exceeds 32 bits"))?;
        Ok(MemoryOperation::Store { address, value })
    } else {
        Ok(MemoryOperation::Read { address })
    }
}

/// Reject a joint proof header inconsistent with the ledger's registered step counts.
pub fn check_joint_kind(steps: impl Iterator<Item = u32>, bytes: &[u8]) -> Result<(), LiveError> {
    joint::Proof::check_header(steps, bytes).map_err(LiveError::joint)
}

struct Order {
    programs: Vec<usize>,
    roles: Vec<u32>,
}

impl TransactionVerifier {
    /// Load DR-041 verifier keys from trusted WASM and interleaving templates.
    /// Register each WASM geometry and padded ROM pair once. Invalid templates,
    /// duplicates or incompatible keys return an error.
    pub fn load(fprime_dir: &Path, wasm: &[&Run], il_template: &Run) -> Result<Self, LiveError> {
        let Templates {
            setup,
            circuits,
            programs,
            ..
        } = Templates::load(fprime_dir, wasm, il_template)?;
        let inner = joint::Verifier::load(&setup, circuits).map_err(LiveError::joint)?;
        Ok(Self { inner, programs })
    }

    fn interleaving(&self) -> usize {
        self.programs.len() - 1
    }

    fn shape(&self, index: usize) -> &JointMemoryShape {
        self.inner.shape(index).expect("registered circuit")
    }

    fn check_program(&self, index: usize, start: &RunStart) -> Result<(), LiveError> {
        if start.geometry != self.programs[index].geometry {
            return Err(LiveError::Input(
                "program geometry differs from trusted circuit",
            ));
        }
        if start.rom != self.shape(index).rom() {
            return Err(LiveError::Input("program ROM differs from trusted circuit"));
        }
        Ok(())
    }

    fn order<'a>(
        &self,
        wasm: impl Iterator<Item = (Option<u32>, MemoryGeometry, &'a [u32])>,
    ) -> Result<Order, LiveError> {
        let mut seen = BTreeSet::new();
        let mut programs = Vec::new();
        let mut roles = Vec::new();
        for (run, (role, geometry, rom)) in wasm.enumerate() {
            let role = role
                .filter(|id| seen.insert(*id))
                .ok_or(LiveError::Transaction(TransactionReject::Coroutine { run }))?;
            let index = (0..self.interleaving())
                .find(|&i| self.programs[i].geometry == geometry && self.shape(i).rom() == rom)
                .ok_or(LiveError::Input(
                    "the WASM program image and geometry have no trusted circuit",
                ))?;
            roles.push(role);
            programs.push(index);
        }
        programs.push(self.interleaving());
        Ok(Order { programs, roles })
    }
}

#[cfg(test)]
#[path = "../../tests/unit/create_history.rs"]
mod create_history;

#[cfg(test)]
mod tests {
    use super::check_joint_kind;

    #[test]
    fn only_one_encoding_matches_the_registered_lengths() {
        for lengths in [[1, 1, 1], [2, 1, 1], [1, 64, 1], [1, 1, 2]] {
            let expected = if lengths == [1, 1, 1] { 17 } else { 15 };
            for version in [0u8, 1, 2, 3] {
                for kind in [15u8, 16, 17] {
                    let header = [b'P', b'G', b'L', kind, version];
                    assert_eq!(
                        check_joint_kind(lengths.into_iter(), &header).is_ok(),
                        kind == expected && matches!(version, 1 | 2),
                        "lengths={lengths:?} kind={kind} version={version}"
                    );
                }
            }
        }
        assert!(check_joint_kind(std::iter::empty(), b"PGL\x11\x01").is_err());
        assert!(check_joint_kind(std::iter::empty(), b"PGL\x0f\x02").is_err());
        assert!(check_joint_kind([0].into_iter(), b"PGL\x0f\x01").is_err());
        assert!(check_joint_kind([1, 0].into_iter(), b"PGL\x0f\x02").is_err());
        for trunc in 0..5 {
            assert!(check_joint_kind([1].into_iter(), &b"PGL\x11\x01"[..trunc]).is_err());
        }
    }
}
