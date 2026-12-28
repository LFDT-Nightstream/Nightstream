//! DR-041 ordered executions. Register each circuit once. Supply its index for
//! every lane that uses it, in the order expected by the application. Lanes
//! have separate memory and state even when they share a circuit. Each new
//! execution resets both and extends the lane's history.
//!
//! The verifier needs trusted circuit definitions, lane order and execution
//! starts. The caller authenticates these inputs and applies application rules
//! to the verified claims. The `prover` feature adds trace capture and proving.
//!
//! Use only public traces, inputs and memory images. Witness construction uses
//! data-dependent memory accesses and sorting. RAM commitments do not hide these inputs.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use crate::compress::{CompressError, MAX_RUNS, VerificationKey};
use crate::support::wire::{Kind, Reader};
use crate::{
    Affine, AssemblyError, CompressedReject, FormatError, Fq, JointMemoryError, JointMemoryShape,
    LaneAssembly, LaneIvcKey, MemoryGeometry, MemoryPort, Package, Row, RunStatement, Span,
    StepBuilder, StepCircuit, Var, verify_lane_ivc_compressed,
};

#[cfg(feature = "prover")]
mod prove;
#[cfg(feature = "prover")]
pub use prove::{Checkpoint, Execution, LaneTimings, Prover, Run, Step, Trace};
#[cfg(all(test, feature = "prover"))]
mod tests;

type Root = [Fq; 4];
const ZERO: Root = [Fq::ZERO; 4];
const INDEX_BITS: usize = 6;
const MAX_STEPS: u32 = 1 << INDEX_BITS;

/// A rejected registration, execution, checkpoint or proof.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    Memory(JointMemoryError),
    Assembly(AssemblyError),
    Input(&'static str),
    Compression(CompressError),
    Verification(CompressedReject),
    Encoding(FormatError),
    #[cfg(feature = "prover")]
    Ivc(crate::IvcError),
    Failed,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Input(message) => f.write_str(message),
            Self::Failed => f.write_str("a previous step failed"),
            error => write!(f, "{error:?}"),
        }
    }
}

impl core::error::Error for Error {}

impl From<JointMemoryError> for Error {
    fn from(error: JointMemoryError) -> Self {
        Self::Memory(error)
    }
}

impl From<FormatError> for Error {
    fn from(error: FormatError) -> Self {
        Self::Encoding(error)
    }
}

/// The trusted folding package and public seed shared by both sides.
pub struct Setup {
    package: Package,
    seed: [u8; 32],
}

impl Setup {
    pub fn new(package: Package, seed: [u8; 32]) -> Self {
        Self { package, seed }
    }
}

/// A compiled application step with its ordered memory relation and layout.
pub struct Circuit {
    shape: JointMemoryShape,
    geometry: MemoryGeometry,
    lane_inputs: usize,
    step: StepCircuit,
    spans: Vec<Span>,
}

impl Circuit {
    /// Build the application over state, auxiliary inputs and memory ports.
    /// The first `lane_inputs` auxiliary values must be zero or ±1. Rejects
    /// incompatible geometry, input widths or an invalid application circuit.
    pub fn new(
        shape: JointMemoryShape,
        geometry: MemoryGeometry,
        lane_inputs: usize,
        application: impl FnOnce(&mut StepBuilder<Row>, &[Affine], &[Var], &[MemoryPort]) -> Vec<Affine>,
    ) -> Result<Self, Error> {
        let (ram_words, slots, state_width) = shape.dimensions();
        if shape.rom().len().ilog2() as usize != geometry.r
            || ram_words.ilog2() as usize != geometry.mu
            || slots != geometry.b_ops
            || !(1..=MAX_STEPS as usize).contains(&geometry.n)
            || geometry.s_max == 0
            || geometry.n.checked_mul(geometry.s_max).is_none()
        {
            return Err(JointMemoryError::InvalidGeometry.into());
        }
        if lane_inputs > shape.application_input_width() {
            return Err(Error::Input("too many single-lane application inputs"));
        }
        let step = shape.circuit(application)?;
        let mut spans = step.fields();
        spans[..shape.bit_inputs()].fill(Span::Lane);
        let aux = shape.bit_inputs() + state_width;
        spans[aux..aux + lane_inputs].fill(Span::Lane);
        let index = shape.private_inputs() + 2 * ZERO.len();
        spans[index..index + INDEX_BITS].fill(Span::Lane);
        Ok(Self {
            shape,
            geometry,
            lane_inputs,
            step,
            spans,
        })
    }

    pub fn shape(&self) -> &JointMemoryShape {
        &self.shape
    }

    pub fn step(&self) -> &StepCircuit {
        &self.step
    }

    pub fn spans(&self) -> &[Span] {
        &self.spans
    }
}

/// Fresh RAM and application state for one lane of one execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Start {
    pub ram: Vec<u32>,
    pub initial: Vec<Fq>,
}

impl Start {
    fn boundary(&self, shape: &JointMemoryShape) -> Result<Root, Error> {
        Ok(shape.committed_root(&self.ram, &self.initial)?)
    }
}

/// Terminal state and RAM commitment after exactly this many steps in one execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Claim {
    pub steps: u32,
    pub final_state: Vec<Fq>,
    pub ram_commitment: [Fq; 4],
}

/// Claims grouped by execution in lane order, with one canonical compressed proof.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Proof {
    pub claims: Vec<Vec<Claim>>,
    pub compressed: Vec<u8>,
}

impl Proof {
    /// Check the header for a set of direct-eligible lanes using their total
    /// step counts. Reject empty or zero lengths, unsupported versions and
    /// inconsistent encoding kinds. Only [Verifier::verify] checks the proof.
    pub fn check_header(steps: impl Iterator<Item = u32>, bytes: &[u8]) -> Result<(), Error> {
        let version = match bytes.get(4).copied() {
            Some(v @ (1 | 2)) => v,
            Some(v) => return Err(FormatError::Version(v).into()),
            None => return Err(FormatError::Header.into()),
        };
        Self::check_encoding(steps, true, version, bytes)
    }

    fn check_encoding(
        mut steps: impl Iterator<Item = u32>,
        eligible: bool,
        version: u8,
        bytes: &[u8],
    ) -> Result<(), Error> {
        let first = steps
            .next()
            .ok_or(Error::Input("invalid joint run length"))?;
        let mut direct = eligible;
        for count in core::iter::once(first).chain(steps) {
            if count == 0 {
                return Err(Error::Input("invalid joint run length"));
            }
            direct &= count == 1;
        }
        let kind = if direct {
            Kind::FactoredFreshProof
        } else {
            Kind::CompressedFinalProof
        };
        Reader::versioned(bytes, kind, version)?;
        Ok(())
    }
}

struct Registration {
    shape: JointMemoryShape,
    geometry: MemoryGeometry,
    #[cfg(feature = "prover")]
    lane_inputs: usize,
    key: LaneIvcKey,
}

impl Registration {
    fn total(&self, prior: u32, steps: u32) -> Result<u32, Error> {
        let g = self.geometry;
        let limit = self.key.lane_key().shape().max_folds().min(MAX_STEPS);
        if steps == 0 || steps as usize > g.n * g.s_max || !(steps as usize).is_multiple_of(g.n) {
            return Err(Error::Input("invalid joint run length"));
        }
        prior
            .checked_add(steps)
            .filter(|&total| total <= limit)
            .ok_or(Error::Input("invalid joint run length"))
    }
}

#[derive(Clone, Copy, Default)]
struct History {
    steps: u32,
    root: Root,
}

impl History {
    fn append(&mut self, lane: &Registration, initial: Root, claim: &Claim) -> Result<Root, Error> {
        self.steps = lane.total(self.steps, claim.steps)?;
        let terminal = lane
            .shape
            .root_from_commitment(claim.ram_commitment, &claim.final_state)?;
        self.root = JointMemoryShape::ordered_link(self.root, initial, claim.steps, terminal);
        Ok(terminal)
    }
}

/// Public circuit registrations and their pinned compression key.
#[derive(Clone)]
pub struct Verifier {
    lanes: Arc<[Registration]>,
    pinned: VerificationKey,
}

impl Verifier {
    /// Build verifier keys from trusted circuits in registration order.
    /// Rejects an empty registry or circuits incompatible with the package.
    pub fn load(setup: &Setup, circuits: Vec<Circuit>) -> Result<Self, Error> {
        Self::register(setup, circuits, |_| ()).map(|(verifier, _)| verifier)
    }

    fn register<T>(
        setup: &Setup,
        circuits: Vec<Circuit>,
        retain: impl Fn(&LaneAssembly) -> T,
    ) -> Result<(Self, Vec<T>), Error> {
        if circuits.is_empty() {
            return Err(Error::Input("expected at least one circuit"));
        }
        let (layouts, blocks): (Vec<_>, Vec<_>) = circuits
            .into_iter()
            .map(|c| ((c.shape, c.geometry, c.lane_inputs), (c.step, c.spans)))
            .unzip();
        let assemblies =
            LaneAssembly::batch(setup.package.clone(), blocks).map_err(Error::Assembly)?;
        let pinned = VerificationKey::new(&setup.seed, assemblies[0].layout().m())
            .map_err(Error::Compression)?;
        let mut lanes = Vec::with_capacity(layouts.len());
        let mut retained = Vec::with_capacity(layouts.len());
        for ((shape, geometry, _lane_inputs), assembly) in layouts.into_iter().zip(assemblies) {
            retained.push(retain(&assembly));
            let key = LaneIvcKey::new(assembly, setup.seed);
            if geometry.n > key.lane_key().shape().max_folds() as usize {
                return Err(Error::Input("a batch exceeds the lane key's fold limit"));
            }
            lanes.push(Registration {
                shape,
                geometry,
                #[cfg(feature = "prover")]
                lane_inputs: _lane_inputs,
                key,
            });
        }
        Ok((
            Self {
                lanes: lanes.into(),
                pinned,
            },
            retained,
        ))
    }

    pub fn shape(&self, index: usize) -> Option<&JointMemoryShape> {
        self.lanes.get(index).map(|lane| &lane.shape)
    }

    pub fn key(&self, index: usize) -> Option<&LaneIvcKey> {
        self.lanes.get(index).map(|lane| &lane.key)
    }

    fn check_order(&self, order: &[usize]) -> Result<(), Error> {
        if !(1..=MAX_RUNS).contains(&order.len()) || order.iter().any(|&i| i >= self.lanes.len()) {
            return Err(Error::Input("expected one to 64 registered lanes"));
        }
        Ok(())
    }

    /// Verify one or more executions against the caller's trusted circuit indices
    /// and fresh starts, in execution order and then lane order. Rejects a mismatch
    /// in count, layout, state, commitment or proof. Use the claims only on success.
    pub fn verify(&self, order: &[usize], starts: &[&[Start]], proof: &Proof) -> Result<(), Error> {
        self.check_order(order)?;
        if starts.is_empty()
            || starts.len() != proof.claims.len()
            || starts.len() > MAX_STEPS as usize
        {
            return Err(Error::Input(
                "expected matching nonempty executions and claims",
            ));
        }
        let mut histories = vec![History::default(); order.len()];
        for (group, claims) in starts.iter().zip(&proof.claims) {
            if group.len() != order.len() || claims.len() != order.len() {
                return Err(Error::Input("lane count differs from the registration"));
            }
            for (i, &index) in order.iter().enumerate() {
                let lane = &self.lanes[index];
                histories[i].append(lane, group[i].boundary(&lane.shape)?, &claims[i])?;
            }
        }
        let statements = order
            .iter()
            .zip(&histories)
            .map(|(&index, history)| RunStatement {
                key: &self.lanes[index].key,
                steps: history.steps,
                z0: &ZERO,
                zn: &history.root,
            })
            .collect::<Vec<_>>();
        Proof::check_encoding(
            statements.iter().map(|run| run.steps),
            statements
                .iter()
                .all(|run| run.key.setup().is_direct_fresh()),
            statements[0].key.lane_key().protocol().version(),
            &proof.compressed,
        )?;
        verify_lane_ivc_compressed(&self.pinned, &statements, &proof.compressed)
            .map_err(Error::Verification)
    }
}
