//! # ProtogaLattice v1: prover, verifier and final check
//!
//! ```ignore
//! use protogalattice::{Cpu, LaneAssembly, LaneIvc, LaneIvcKey, Package, Row, Secret, StepBuilder, verify_lane_ivc};
//!
//! // The application's step, on a state of 4 elements, built in Rust (DR-014's step builder).
//! let mut b = StepBuilder::new(Row, 4, private_inputs);
//! // … gates and assertions on b.input_state() and b.private_inputs() …
//! let app = b.finish(&next_state_forms)?;
//!
//! // Lean's package for the step circuit F' on the lane cube (DR-018, DR-027, DR-030), the same
//! // for every application, with the application attached in Rust on DR-033's span layout, one
//! // `Span` an own column: `Span::Field` for a field value, `Span::Lane` for a bit its rows
//! // check. Once per application and seed, under the profile Lean emitted the circuit for.
//! let fprime = Package::from_bytes(&fprime_ccs, &fprime_program, fprime_inputs)?;
//! let assembly = LaneAssembly::new(fprime.clone(), app.clone(), &spans)?;
//! let setup = LaneIvcKey::new(assembly.clone(), seed).prover_setup();
//!
//! // Prover: one recursive step per application step, on the step's private inputs, at most
//! // L = 64. The application's `execute` gives the next state; a step it rejects leaves the run
//! // as it was.
//! let cpu = Cpu::default();
//! let mut ivc = LaneIvc::start(&assembly, &setup, &cpu, &z0)?;
//! for inputs in steps {
//!     ivc.step(&inputs)?;                      // inputs: &[Secret<Fq>]
//! }
//! let zn = ivc.state().to_vec();
//! let proof = ivc.finish()?.map(|p| p.to_bytes());   // None after no step
//!
//! // Verifier (wasm32 is fine; `--no-default-features`): public data only, no backend. It
//! // attaches its own copy of the application, and the key derives pgl/pp, the tags and the
//! // public cells from the assembled CCS, the package's profile and the seed.
//! let key = LaneIvcKey::new(LaneAssembly::new(fprime, app, &spans)?, seed);
//! verify_lane_ivc(&key, n, &z0, &zn, proof.as_deref())?;   // or Err(IvcReject::…)
//! ```
//!
//! `LaneIvc` and `verify_lane_ivc` are built on the step's prover and verifier,
//! `prove_lane(&setup, &cpu, &mut run_state, z)` and `verify_lane(key, &acc, &input_state,
//! &bundle)`, and on its final check. The runs compress (DR-028, amended by DR-033's item 6, the
//! `compress` feature):
//!
//! ```ignore
//! // A transaction's runs, each its key and the run before its last fold, share one argument in
//! // place of the last folds and the witnesses. The prover key commits v1's key polynomial once
//! // per process.
//! let prover_key = compress::ProverKey::new(&seed, 1 << 19)?;
//! let compressed = compress_lane_ivc(&prover_key, &[(&key, &ivc)])?.to_bytes();
//! // A node: the pinned verification key, each run's statement and the bytes.
//! let vk = compress::VerificationKey::new(&seed, 1 << 19)?;
//! let runs = [RunStatement { key: &key, steps: n, z0: &z0, zn: &zn }];
//! verify_lane_ivc_compressed(&vk, &runs, &compressed)?;   // or Err(CompressedReject::…)
//! ```
//!
//! Module map. Each protocol is one private module of plain data and pure functions, holding both
//! its prover math and its verifier checks; the prover halves are behind the `prover` feature.
//!
//! | module | Lean |
//! |---|---|
//! | `lifecycle` | `Spec/IVC/Scheme/V1.lean` (`LaneIVC`: `stateHash`, `verify`, `finalCheck`, `proveStep`, `prove`): v1's IVC over the step in one slot, at most `L = 64` steps, over a `LaneAssembly` of Lean's `F'` (`LaneIvcKey`, `LaneFinalProof`, `verify_lane_ivc`, `IvcReject`; `LaneIvc`, `IvcError`) |
//! | `lifecycle::compressed` | `Implementation/IVC/Verifier/Final.lean` (`CompressSetup.game`): the compressed final proof of several runs (`compress_lane_ivc`, `verify_lane_ivc_compressed`, `compress` feature) |
//! | `folding` | `Implementation/Folding/Lane/Computation/{Layout,Verifier,Prover,Step,Decide,Run}.lean` on `Implementation/Folding/Stack/Computation/{Acc,Reads,Twist,Step}.lean`: v1's step, DR-030's on the lane cube, with DR-027's transcript, readings' stack, twist, checks and fold; its verifier (`LaneKey`, `Layout`, `verify_lane`), its final check on a public witness, its setup (`LaneSetup`) and its honest prover and run (`prove_lane`, `LaneRunState`, `decide_lane`) |
//! | `folding::transcript::rounds` | `Implementation/Transcript/FiatShamir/Rounds.lean` (`domainLabel`, `accDomainLabel`, `scRounds`), `Statement`, `statementAbsorbs`: the front of the step's transcript, up to ρ |
//! | `folding::transcript::bundle` | `encodeBundle`, `decodeBundle`, `decodeProof`, `RejectReason`: the bundle's body, `Commitment` and `Reject` |
//! | `folding::claims::merged` | `AccLin`, `eTildeC`, `eqLoEltC`, `Implementation/Folding/Merged/Computation/Prover.lean`: DR-015's merged sum-check on an accumulator's linear equation, its weights and the prover's shared table kernels |
//! | `folding::claims::range` | `Implementation/Folding/Range/Computation/NC.lean`, `Implementation/Folding/Range/Computation/Rq.lean` (`derivedClaim`, `ncTheta`) |
//! | `compress` | `Implementation/Folding/Lane/Computation/Compress.lean`, `Implementation/Folding/Lane/Computation/CompressError.lean`: DR-028's argument for the runs' final checks (`compress::prove`, `compress::verify`) on Akita, with its pinned schedules and the committed Ajtai key with its pinned verification key (`compress` feature) |
//! | `circuit::ccs` | `Implementation/CCS/Computation/Field.lean`, `Implementation/CCS/Computation/Prover.lean`, `claimLC` |
//! | `circuit::ccs::shape` | the sizes every other module reads (`StepShape`, the parameter words) |
//! | `circuit::ccs::builder` | DR-014's step builder: a step's CCS and its `execute` |
//! | `circuit::fprime::package` | `Implementation/Export/Circuits/LanePackageVectors.lean`'s witness program (`Recipe.values`): Lean's package for `F'` on the lane cube (DR-018, DR-027, DR-030), loaded and run |
//! | `circuit::fprime::assembly` | `Implementation/Circuits/Assembly/Block.lean` (`assemble`, `blockColumn`), `Implementation/Circuits/Assembly/Assembly.lean` (`assembleCells`), `Implementation/FPrime/CCS.lean` (`laneFprimeCCS`), `Proofs/FPrime/V1.lean` (`V1LaneFits`, v1's layout): an application's block attached to `F'` (`LaneAssembly`) |
//! | `circuit::memory` | `Implementation/Nebula/Circuit/Framing.lean` (`planDigest`, `etaChallenges`, `initRootWords`), `Implementation/Nebula/Circuit/StepRows.lean` (`chainLink`, `fingerprintF`), `Proofs/Nebula/Circuit/Encodings.lean` (`encodeOp`, `encodeScan`): the memory check's geometry, plan and `D_init`, its sponge and record chains, and each slot's lane bits, `η` and fingerprints under `prover` |
//! | `circuit::memory::segment` | DR-029 segmented memory, `Honest.witness` and `ClaimChecks` at `b7ebe191` |
//! | `circuit::memory::run` | `Implementation/Nebula/Circuit/WholeRun/Words.lean` (`RunWords`), `Implementation/Nebula/Circuit/WholeRun/Close.lean` (`CloseWords`, `claimWords`), `Proofs/Nebula/Circuit/WholeRun/HonestWitness.lean` (`RunHonest.witness`), `Implementation/Nebula/Circuit/WholeRun/CloseRun.lean` (`CloseBlock.v1Lane_sound`), `Spec/Nebula/Memory/WholeRun.lean` (`Statement`, `Accepts`): DR-037's whole-run memory check, its carry, digests, word layouts and claim checks, and its honest prover under `prover` (`RunWitness`) |
//! | `circuit::apps::poseidon2` | `Implementation/CCS/Computation/Poseidon2.lean` (DR-009), built through `circuit::ccs::builder` |
//! | `circuit::apps::chain` | `Proofs/Circuits/Assembly/ChainApp.lean` (`chainF`, `chainApp`): DR-018's reference application, built through `circuit::ccs::builder` |
//! | `circuit::apps::counter`, `circuit::apps::inverse` | none, as for any application: two more applications on the state of 4, built through `circuit::ccs::builder`, which the tests run |
//! | `support::wire` | canonical bytes beyond Lean's (not covered by any DR yet) |
//! | `support::sumcheck` | `Foundations/Sumcheck/Computation/SumCheck.lean`, `Foundations/Sumcheck/Computation/SumCheckTab.lean`, `roundPoly`, `roundClaim`, `compress` |
//! | `support::prover` | `Implementation/CCS/Computation/Field.lean`'s `pubOf`: `ProveError`, the padded assignment and the fresh commitment |
//! | `support::commitment` | `Foundations/Ring/Rq/Setup.lean`, `Foundations/Ring/Rq/Ajtai.lean`, `ppPattern` |
//! | `support::backend` | the compute SPI, the secret type and the CPU reference kernels |
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;
// Threads (`support::par`).
#[cfg(any(test, feature = "std"))]
extern crate std;

mod circuit;
#[cfg(feature = "compress")]
pub mod compress;
mod folding;
mod lifecycle;
mod support;

#[cfg(test)]
mod tests;

pub use pgl_arith::{Challenge, E, Fq, Rq};

pub use circuit::apps as circuits;
#[cfg(feature = "prover")]
pub use support::backend;

pub use circuit::fprime::assembly::{Application, AssemblyError, CellRule, JoinedBlock, LaneAssembly};
pub use circuit::ccs::builder::{Affine, BuildError, Pow7, Row, RowKind, StepBuilder, StepCircuit, Var};
pub use folding::transcript::bundle::{Commitment, Reject};
pub use circuit::ccs::{Ccs, CcsError, CcsSummary, Cell, MAX_LOG_SIZE, Term};
pub use folding::{LaneAccInstance, LaneAccumulator, LaneBundle, LaneGenerators, LaneKey, LaneProtocol, LaneSetup, Layout, LayoutError, Span, verify_lane};
#[cfg(feature = "compress")]
pub use lifecycle::{CompressedFinalProof, CompressedReject, RunStatement, verify_lane_ivc_compressed};
pub use lifecycle::{IvcReject, LaneFinalProof, LaneIvcKey, verify_lane_ivc};
#[cfg(all(feature = "compress", feature = "prover"))]
pub use lifecycle::{compress_finished_runs, compress_lane_ivc};
pub use circuit::memory::joint::{JointMemoryError, JointMemoryShape, JointTransition, MemoryPort};
#[cfg(feature = "prover")]
pub use circuit::memory::joint::{MemoryOperation, MemoryWitness};
pub use circuit::memory::{ClaimReject, MemoryClaim, claim_checks, state_digest};
pub use circuit::memory::{AppShape, CloseWords, IvcRun, MemoryError, MemoryGeometry, MemoryPlan, RunWords, WholeRunClaim, WholeRunReject, Word, claim_digest, run_state_digest, whole_run_checks};
pub use circuit::fprime::package::{LeanBlock, Package, PackageError};
pub use support::commitment::{KeySpec, PpDigest, SetupError};
#[cfg(all(feature = "prover", feature = "compress"))]
pub use support::commitment::{SharedCommitmentKey, SharedKeyCoverage};
pub use circuit::ccs::shape::{Profile, ShapeError, StepShape};
pub use support::wire::FormatError;

#[cfg(feature = "prover")]
pub use support::backend::{Assignment, Cpu, Secret, SecretVec, Witness};
#[cfg(feature = "prover")]
pub use circuit::ccs::builder::ExecuteError;
#[cfg(feature = "prover")]
pub use folding::{LaneRunState, decide_lane, prove_lane};
#[cfg(feature = "prover")]
pub use lifecycle::{IvcError, LaneIvc};
#[cfg(feature = "prover")]
pub use circuit::memory::{HonestRun, MemoryStep, StepRecords};
#[cfg(feature = "prover")]
pub use circuit::memory::{FinalScan, OpRecords, OpSlot, RunPublic, RunStep, RunWitness, ScanSlot};
#[cfg(feature = "prover")]
pub use support::prover::ProveError;
