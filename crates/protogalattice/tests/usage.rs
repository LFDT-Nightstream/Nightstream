//! The design's Usage section, compiled: if the public API drifts from what `crates/DESIGN.md`
//! shows, this file stops building.
//!
//! Call site 1 is a node that builds its application's step with `StepBuilder`, attaches it to
//! Lean's package for the step circuit on the lane cube (DR-018, DR-027, DR-030), proves at most
//! 64 steps recursively and publishes one final proof.
//! Call site 2 verifies that proof from public data and builds without `prover`. The runnable
//! versions are `tests::lane_ivc` and the `ivc_vectors` example.

use protogalattice::backend::BackendError;
use protogalattice::{
    Application, AssemblyError, BuildError, Cpu, Fq, IvcError, IvcReject, KeySpec, LaneAssembly, LaneIvc, LaneIvcKey, LaneSetup, Package, PackageError, Row, Secret, SetupError,
    StepBuilder, StepCircuit, verify_lane_ivc,
};

/// The node's own error type: every library error converts into it.
#[derive(Debug)]
#[allow(dead_code)] // the payloads are read by `Debug`
enum NodeError {
    Package(PackageError),
    Build(BuildError),
    Assembly(AssemblyError),
    Setup(SetupError),
    Ivc(IvcError),
    Backend(BackendError),
    Reject(IvcReject),
}

impl From<PackageError> for NodeError {
    fn from(e: PackageError) -> Self {
        NodeError::Package(e)
    }
}
impl From<BuildError> for NodeError {
    fn from(e: BuildError) -> Self {
        NodeError::Build(e)
    }
}
impl From<AssemblyError> for NodeError {
    fn from(e: AssemblyError) -> Self {
        NodeError::Assembly(e)
    }
}
impl From<SetupError> for NodeError {
    fn from(e: SetupError) -> Self {
        NodeError::Setup(e)
    }
}
impl From<IvcError> for NodeError {
    fn from(e: IvcError) -> Self {
        NodeError::Ivc(e)
    }
}
impl From<BackendError> for NodeError {
    fn from(e: BackendError) -> Self {
        NodeError::Backend(e)
    }
}
impl From<IvcReject> for NodeError {
    fn from(e: IvcReject) -> Self {
        NodeError::Reject(e)
    }
}

/// Lean's package for the step circuit, the same for every application: the CCS's bytes, the
/// witness program and the number of input columns, from `lake exe pgl-lane-package`.
struct Published {
    ccs: Vec<u8>,
    witness_program: Vec<u8>,
    inputs: usize,
}

impl Published {
    fn load(&self) -> Result<Package, PackageError> {
        Package::from_bytes(&self.ccs, &self.witness_program, self.inputs)
    }
}

/// `F'`'s package.
fn lean_package() -> Published {
    unimplemented!("vectors/lane_package/, decompressed")
}

/// The application's step on a state of 4 elements: add a private amount to `z_0`, which must not
/// be 0, and count the steps in `z_3`. The private inputs are the amount and its inverse.
fn application() -> Result<StepCircuit, BuildError> {
    let mut b = StepBuilder::new(Row, 4, 2);
    let (z, amount) = (b.input_state(), b.private_inputs());
    let one = b.mul(amount[0], amount[1]);
    b.assert_eq(one, Fq::ONE);
    b.finish(&[z[0] + amount[0], z[1].into(), z[2].into(), z[3] + Fq::ONE])
}

// --- Call site 1: the node's prover -------------------------------------------------------------

/// The assembly and its setup, built once at node start: the package is loaded, the application
/// attached on v1's layout, the shape derived, the tags and proof length recorded, the pp digest
/// computed. The key stays a seed.
struct Prover {
    assembly: LaneAssembly,
    setup: LaneSetup,
    cpu: Cpu,
}

impl Prover {
    fn new(fprime: &Published, seed: [u8; 32]) -> Result<Prover, NodeError> {
        // The application attached, in Rust, every own column a field value on 41 lanes.
        let app = Application::from(application()?);
        let assembly = LaneAssembly::new(fprime.load()?, app.clone(), &app.fields())?;
        let setup = LaneSetup::new(assembly.to_ccs(), assembly.layout().clone(), assembly.profile(), KeySpec::Seed(seed))?;
        Ok(Prover { assembly, setup, cpu: Cpu::default() })
    }

    /// One step per entry of `steps`, each the step's private inputs, from `z0`: the final state
    /// and the final proof's bytes, or no proof after no step.
    fn prove_trace(&self, z0: &[Fq], steps: &[[Secret<Fq>; 2]]) -> Result<(Vec<Fq>, Option<Vec<u8>>), NodeError> {
        let mut ivc = LaneIvc::start(&self.assembly, &self.setup, &self.cpu, z0)?; // StateWidth unless z0 has 4 elements
        for inputs in steps {
            ivc.step(inputs)?; // Execute(Unsatisfied) for an amount of 0, Full after 64 steps; the run is as it was
        }
        let zn = ivc.state().to_vec();
        Ok((zn, ivc.finish()?.map(|proof| proof.to_bytes()))) // U_n ‖ the last input state ‖ the bundle ‖ the witness
    }
}

// --- Call site 2: the verifier (public data only; builds with --no-default-features) ------------

/// Does `proof` show `n` steps of the application from `z0` to `zn`? The verifier attaches its own
/// copy of the application to Lean's package, so the key derives `pgl/pp` and the public cells
/// from a CCS it built itself.
fn check_trace(fprime: &Published, seed: [u8; 32], n: u32, z0: &[Fq], zn: &[Fq], proof: Option<&[u8]>) -> Result<(), NodeError> {
    let app = Application::from(application()?);
    let key = LaneIvcKey::new(LaneAssembly::new(fprime.load()?, app.clone(), &app.fields())?, seed);
    verify_lane_ivc(&key, n, z0, zn, proof)?; // Err(IvcReject::OutputHash), Err(IvcReject::Step(Reject::IndexAtCap)) past 64 steps, …
    Ok(())
}

#[test]
#[ignore = "type-checks the Usage section; the package is the caller's"]
fn usage_type_checks() {
    let published = lean_package();
    let prover = Prover::new(&published, [7; 32]).unwrap();
    let z0 = [Fq::ONE; 4];
    let amount = |a: u64| [Secret::new(Fq::reduce(a)), Secret::new(Fq::reduce(a).inv())];
    let (zn, proof) = prover.prove_trace(&z0, &[amount(3), amount(5)]).unwrap();
    check_trace(&published, [7; 32], 2, &z0, &zn, proof.as_deref()).unwrap();
}
