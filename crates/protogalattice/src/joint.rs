use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use crate::compress::{CompressError, MAX_RUNS, VerificationKey};
use crate::support::wire::Kind;
use crate::{
    Affine, AssemblyError, CompressedReject, FormatError, Fq, JointMemoryError, JointMemoryShape,
    LaneAssembly, LaneIvcKey, MemoryGeometry, MemoryPort, Package, Row, RunStatement, Span,
    StepBuilder, StepCircuit, Var, verify_lane_ivc_compressed,
};

mod prove;
mod tests;

type Root = [Fq; 4];
const ZERO: Root = [Fq::ZERO; 4];
const INDEX_BITS: usize = 6;
const MAX_STEPS: u32 = 1 << INDEX_BITS;

#[derive(Clone, Debug, PartialEq, Eq)]
enum Error {
    Memory(JointMemoryError),
    Assembly(AssemblyError),
    Input(&'static str),
    Compression(CompressError),
    Verification(CompressedReject),
    Encoding(FormatError),
    Ivc(crate::IvcError),
    Failed,
}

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

struct Setup {
    package: Package,
    seed: [u8; 32],
}

impl Setup {
    fn new(package: Package, seed: [u8; 32]) -> Self {
        Self { package, seed }
    }
}

#[derive(Clone)]
struct Circuit {
    shape: Arc<JointMemoryShape>,
    geometry: MemoryGeometry,
    lane_inputs: usize,
    block: Arc<(StepCircuit, Vec<Span>)>,
}

impl Circuit {
    fn new(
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
        let step = shape.ordered_circuit(application)?;
        let mut spans = step.fields();
        spans[..shape.bit_inputs()].fill(Span::Lane);
        let aux = shape.bit_inputs() + state_width;
        spans[aux..aux + lane_inputs].fill(Span::Lane);
        let index = shape.private_inputs() + 2 * ZERO.len();
        spans[index..index + INDEX_BITS].fill(Span::Lane);
        Ok(Self {
            shape: Arc::new(shape),
            geometry,
            lane_inputs,
            block: Arc::new((step, spans)),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Start {
    ram: Vec<u32>,
    initial: Vec<Fq>,
}

impl Start {
    fn boundary(&self, shape: &JointMemoryShape) -> Result<Root, Error> {
        Ok(shape.committed_root(&self.ram, &self.initial)?)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Claim {
    steps: u32,
    final_state: Vec<Fq>,
    ram_commitment: [Fq; 4],
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Proof {
    claims: Vec<Vec<Claim>>,
    compressed: Vec<u8>,
}

#[derive(Clone)]
struct Registration {
    shape: Arc<JointMemoryShape>,
    geometry: MemoryGeometry,
    lane_inputs: usize,
    key: LaneIvcKey,
}

impl Registration {
    fn total(&self, prior: u32, steps: u32) -> Result<u32, Error> {
        let g = self.geometry;
        let limit = self.key.lane_key().shape().max_folds().min(MAX_STEPS);
        if steps == 0 || steps as usize > g.n * g.s_max || !(steps as usize).is_multiple_of(g.n) {
            return Err(Error::Input("invalid execution length"));
        }
        prior
            .checked_add(steps)
            .filter(|&total| total <= limit)
            .ok_or(Error::Input("lane exceeds the cumulative step limit"))
    }
}

#[derive(Clone, Copy)]
struct History {
    steps: u32,
    root: Root,
}

struct Verifier {
    lanes: Vec<Registration>,
    pinned: VerificationKey,
}

impl Verifier {
    fn load(setup: &Setup, circuits: &[Circuit]) -> Result<Self, Error> {
        Self::register(setup, circuits, |_| ()).map(|(verifier, _)| verifier)
    }

    fn register<T: Clone>(
        setup: &Setup,
        circuits: &[Circuit],
        retain: impl Fn(&LaneAssembly) -> T,
    ) -> Result<(Self, Vec<T>), Error> {
        if !(1..=MAX_RUNS).contains(&circuits.len()) {
            return Err(Error::Input("expected one to 64 registered lanes"));
        }
        let mut unique = Vec::<&Circuit>::new();
        let mut positions = Vec::with_capacity(circuits.len());
        for circuit in circuits {
            let index = unique
                .iter()
                .position(|c| Arc::ptr_eq(&c.block, &circuit.block))
                .unwrap_or_else(|| {
                    unique.push(circuit);
                    unique.len() - 1
                });
            positions.push(index);
        }
        let blocks = unique.iter().map(|c| (*c.block).clone()).collect();
        let assemblies =
            LaneAssembly::batch(setup.package.clone(), blocks).map_err(Error::Assembly)?;
        let pinned = VerificationKey::new(&setup.seed, assemblies[0].layout().m())
            .map_err(Error::Compression)?;
        let mut compiled = Vec::with_capacity(unique.len());
        for (circuit, assembly) in unique.into_iter().zip(assemblies) {
            let retained = retain(&assembly);
            let key = LaneIvcKey::new(assembly, setup.seed);
            if circuit.geometry.n > key.lane_key().shape().max_folds() as usize {
                return Err(Error::Input("a batch exceeds the lane key's fold limit"));
            }
            compiled.push((
                Registration {
                    shape: Arc::clone(&circuit.shape),
                    geometry: circuit.geometry,
                    lane_inputs: circuit.lane_inputs,
                    key,
                },
                retained,
            ));
        }
        let (lanes, retained) = positions.into_iter().map(|i| compiled[i].clone()).unzip();
        Ok((Self { lanes, pinned }, retained))
    }

    fn histories(&self, starts: &[&[Start]], claims: &[Vec<Claim>]) -> Result<Vec<History>, Error> {
        if starts.len() != claims.len() || starts.len() > MAX_STEPS as usize {
            return Err(Error::Input(
                "execution count differs from the expected starts",
            ));
        }
        let mut histories = vec![
            History {
                steps: 0,
                root: ZERO
            };
            self.lanes.len()
        ];
        for (group, claims) in starts.iter().zip(claims) {
            if group.len() != self.lanes.len() || claims.len() != self.lanes.len() {
                return Err(Error::Input("lane count differs from the registration"));
            }
            for ((lane, history), (start, claim)) in self
                .lanes
                .iter()
                .zip(&mut histories)
                .zip(group.iter().zip(claims))
            {
                history.steps = lane.total(history.steps, claim.steps)?;
                let initial = start.boundary(&lane.shape)?;
                let terminal = lane
                    .shape
                    .root_from_commitment(claim.ram_commitment, &claim.final_state)?;
                history.root =
                    JointMemoryShape::ordered_link(history.root, initial, claim.steps, terminal);
            }
        }
        Ok(histories)
    }

    fn verify(&self, starts: &[&[Start]], proof: &Proof) -> Result<Vec<Vec<Claim>>, Error> {
        if starts.is_empty() {
            return Err(Error::Input("expected a nonempty execution sequence"));
        }
        let histories = self.histories(starts, &proof.claims)?;
        let statements = self
            .lanes
            .iter()
            .zip(&histories)
            .map(|(lane, history)| RunStatement {
                key: &lane.key,
                steps: history.steps,
                z0: &ZERO,
                zn: &history.root,
            })
            .collect::<Vec<_>>();
        let direct = statements
            .iter()
            .all(|run| run.steps == 1 && run.key.setup().is_direct_fresh());
        let kind = if direct {
            Kind::FactoredFreshProof
        } else {
            Kind::CompressedFinalProof
        };
        if proof.compressed.get(3) != Some(&(kind as u8)) {
            return Err(FormatError::Header.into());
        }
        verify_lane_ivc_compressed(&self.pinned, &statements, &proof.compressed)
            .map_err(Error::Verification)?;
        Ok(proof.claims.clone())
    }
}
