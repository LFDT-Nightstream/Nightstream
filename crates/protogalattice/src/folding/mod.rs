//! # v1's step: DR-030's step on the lane cube (`Implementation/Folding/Lane/Computation/{Layout,Verifier,Prover,Step,Decide,Run}.lean`,
//! on DR-027's `Implementation/Folding/Stack/Computation/{Acc,Reads,Twist,Step}.lean`)
//!
//! DR-030 keeps DR-027's step, its transcript, its proof's encoding and its fold, and changes what
//! a witness is. A witness has `m = 2^ℓ₁` ring elements and its `64 m` coefficients are lanes. A
//! layout gives each of the CCS's `2^ℓz` columns a span of lanes, and the CCS has one row a lane,
//! `2^(ℓ₀+ℓ₁)` rows. So the merged sum-check's rows live on the whole cube of `ℓ₀ + ℓ₁` variables,
//! every round has `kh = max(2b, deg + 1)` elements of E, a matrix claim is read through its
//! constant term `e_0`, and the accumulator carries the whole point `ρ`.
//!
//! | module | what | Lean |
//! |---|---|---|
//! | `folding` | the key and the bundle, their bytes | `laneHash` |
//! | `folding::accumulator` | the accumulator in generator form, its digest and its bytes | `LaneAccC`, `laneAccBytes`, `laneAccPattern`, `laneHash` |
//! | `folding::transcript::schedule` | **the one transcript**: the statement and the rounds (`crate::folding::transcript::rounds`), then values, `λ⃗`, claims, `σ`, `δ`, `F`, `α_F`, `c`; the tags and the proof's decoding | `stackChallengesS`, `laneChallenges`, `stackStepPattern`, `encodeStackProof`, `decodeStackProof` |
//! | `folding::claims::twist` | a vector of `E^N` as a multiplier of `R_q ⊗ E` | `negaTwRC`, `twRC`, `mulCoordC`, `mulCoordCoeffC` |
//! | `folding::claims::layout` | the columns' spans of lanes, DR-030's span layout and its words in `pgl/pp`, and the decoding | `LaneLayoutC`, `spanLayoutC`, `spanWords`, `decodeLaneC` |
//! | `folding::claims::reads` | the readings with `e_0`, their stack, the accumulator's equation and the output's `μ_0'` and `K'` | `laneCfOfC`, `readCfC`, `stackCfC`, `stackClaimC`, `laneToLinC`, `kCoeffLC`, `twReadC`, `laneWt0C`, `laneWtKC` |
//! | `folding::verify` | the verifier, its three checks and DR-001's fold | `laneFsCheck`, `laneFsVerify`, `laneHolds`, `laneFinalVC`, `laneOut` |
//! | `folding::decide` | the final check on a public witness | `colDigC`, `laneValC`, `stackRowsC`, `laneRowsC`, `laneDecide` |
//! | `folding::setup` | [`LaneSetup`]: the key, the layout, the cells by column and by row, the commitment key, the pp digest | `FqCCS.padRows`, `pp_laneFprimeIVC` |
//! | `folding::claims::prover` | the encoding, the claims of secret witnesses by element and the twisted reads (`prover`) | `encodeLaneC`, `laneValC`, `laneVTab`, `kCoeffLC_eq_twRead`, `ctAtC_mul_eq_sum` |
//! | `folding::sumcheck::tables` | the merged sum-check's tables by ring element (`prover`) | `laneScC`, `laneTabs`, `laneTExpr` |
//! | `folding::prove` | the honest prover, the run's state and the final check through a backend (`prover`) | `laneFsProof`, `laneFsProve`, `laneHonestClaimsC`, `laneHonestStep`, `laneDecide` |
//!
//! **What it keeps of DR-027's step**: the statement and the rounds (`crate::folding::transcript::rounds`, at
//! `kl = kh`), the schedule after them and its trace, the proof's encoding and decoding, the stack
//! of the readings, the twist and a multiplier's action, the accumulator's equation from its
//! multipliers, the three checks with the public term at the whole point, the fold, and the
//! shape's parameter words. DR-030 keeps DR-015's words, with `m = 2^ℓ₁`. The names `StackTrace`
//! and `StackTags` are DR-027's.
//!
//! **Bytes.** [`LaneKey`] is wire kind 11: the profile, the application's summary with its sizes
//! `ℓ₁` and `ℓz` and its public cells, and the pp digest, the tags recomputed on decode.
//! [`LaneBundle`] is wire kind 13: the step's body, then the proof (`stackProofLen` bytes at
//! `kl = kh`, plus four trailing canonical LE8 DR-041 nonce words on bounded-nonce profiles, e.g.
//! `5,856` bytes at `key28`). Decoders take every size from the [`LaneKey`], refuse any byte
//! more or less, and check canonicality of decoded header/state/commitment words (leaving
//! proof-word canonicality to `verify_lane` / `replay_proof`); [`LaneAccumulator::from_bytes`]
//! recomputes the accumulator digest, while [`LaneBundle::from_bytes`] decodes the body without
//! computing a digest.
//!
//! **The prover** (`prover`) is DR-027's prover body on the lane cube, with DR-030's readings, its
//! own kernels behind the backend's lane session
//! (`Backend::open_lane_step`, `Backend::open_lane_decide`) and its own tables, which no table over
//! the whole cube in E holds ([`prove_lane`], [`LaneRunState`], [`decide_lane`]). Everything else
//! here is public data: the verifier and the final check on a public witness build without
//! `prover`.

mod accumulator;
pub(crate) mod claims;
mod compact;
mod decide;
#[cfg(feature = "prover")]
mod prove;
mod setup;
pub(crate) mod sumcheck;
pub(crate) mod transcript;
mod verify;

pub use accumulator::{LaneAccInstance, LaneAccumulator, LaneGenerators};
pub use compact::LaneProtocol;
#[cfg(feature = "prover")]
pub use claims::prover::SparseColumnWeights;
pub use claims::layout::{Layout, LayoutError, Span};
pub use setup::LaneSetup;
pub use verify::verify_lane;
#[cfg(feature = "prover")]
pub use prove::{LaneRunState, decide_lane, prove_lane};

// The IVC's final check (`crate::lifecycle`) and the pp digest's shape.
pub(crate) use {decide::lane_decide, setup::lane_shape};
// The compression's named values and its check (`crate::compress::claim`).
#[cfg(feature = "compress")]
pub(crate) use decide::equation_of;
// A run's last fresh instance and its sum-check, which the compression proves (`crate::compress`).
#[cfg(all(feature = "compress", feature = "prover"))]
pub(crate) use prove::LaneFresh;

// The prover's kernels (`support::backend::cpu`).
#[cfg(feature = "prover")]
pub(crate) use {
    claims::prover::{encode, pub_z, secret_claims},
    claims::layout::Owners,
    sumcheck::tables::{LaneTableInputs, LaneTables, MatrixRows},
};
// A multiplier's action, which the tables and the compression's check read.
pub(crate) use claims::twist::Multiplier;

// What the tests read beyond the API.
#[cfg(test)]
pub(crate) use {
    decide::{claims, column_value, equation},
    claims::reads::{Readings, linear, stack},
    transcript::schedule::{StackTrace, pattern_of, reading_count, record_step},
    verify::{check_and_fold, checks, transcript, verify_traced},
};
#[cfg(all(test, feature = "prover"))]
pub(crate) use {claims::prover::twisted_reads, prove::prove_on};

use alloc::vec::Vec;

use pgl_arith::{Fq, codec};

use crate::folding::transcript::bundle::{Body, Commitment};
use crate::circuit::ccs::CcsSummary;
use crate::support::commitment::PpDigest;
use crate::circuit::ccs::shape::{Profile, ShapeError, StepShape};
use crate::support::wire::{FormatError, Kind, Reader, Writer};

pub(crate) use accumulator::record_acc;
#[cfg(feature = "prover")]
pub(crate) use transcript::schedule::zero_proof_nonces;
pub(crate) use transcript::schedule::{StackTags, T, ell2};

/// What a step verifier on the lane cube holds: the shape, the application's summary (terms,
/// sizes, the state width and the public cells, which `P_l` reads; no other cells), the pp digest,
/// and the tags and proof length recorded from them (`laneHash`: DR-027's step pattern at
/// `kl = kh`, and the lane accumulator's). Small and public: a browser or a light client builds one
/// from public data, or decodes one from [`LaneKey::to_bytes`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaneKey {
    shape: StepShape,
    summary: CcsSummary,
    pp: PpDigest,
    tags: StackTags,
    protocol: LaneProtocol,
}

impl LaneKey {
    /// A verifier key on the lane cube from public data: the application's summary at its own
    /// sizes ([`CcsSummary::unpadded`], `2^(ℓ₀+ℓ₁)` rows and `2^ℓz` columns), the profile and the pp
    /// digest.
    pub fn new(summary: CcsSummary, profile: &Profile, pp: PpDigest) -> Result<LaneKey, ShapeError> {
        Self::new_for_protocol(summary, profile, pp, LaneProtocol::V1)
    }

    /// Builds the verifier key for the caller's trusted package and protocol version.
    pub fn new_for_protocol(summary: CcsSummary, profile: &Profile, pp: PpDigest, protocol: LaneProtocol) -> Result<Self, ShapeError> {
        Ok(Self::from_shape(StepShape::new(&summary, profile)?, summary, pp, protocol))
    }

    pub(crate) fn from_shape(shape: StepShape, summary: CcsSummary, pp: PpDigest, protocol: LaneProtocol) -> LaneKey {
        let tags = StackTags::record(&shape, protocol);
        LaneKey { shape, summary, pp, tags, protocol }
    }

    pub fn protocol(&self) -> LaneProtocol {
        self.protocol
    }

    pub fn shape(&self) -> &StepShape {
        &self.shape
    }
    pub fn summary(&self) -> &CcsSummary {
        &self.summary
    }
    pub fn pp(&self) -> PpDigest {
        self.pp
    }
    /// Proof words carried by a step bundle: `stackProofLen / 8` plus four trailing nonce words
    /// on bounded-nonce profiles (`744` at v1, `732` at `key28`).
    pub(crate) fn proof_words(&self) -> usize {
        self.tags.proof_words() + self.shape.bounded_nonce_words()
    }
    /// Step proof length in bytes (`5,952` at v1; `5,856` at `key28` including the four DR-041
    /// nonce words).
    pub fn proof_len(&self) -> usize {
        codec::WORD_BYTES * self.proof_words()
    }
    pub(crate) fn tags(&self) -> &StackTags {
        &self.tags
    }

    /// Versioned canonical bytes, wire kind 11 (`crate::support::wire`): the profile, `ℓ₁` and
    /// `ℓz`, the summary with its public cells, and the pp digest. Profiles with `op_bound == 128`
    /// use `protocol.version()` (`1` for v1, `2` for compact v2); bounded-nonce profiles
    /// (`op_bound < 128`) use `protocol.version() + 2` (`3` for v1, `4` for compact v2) and
    /// serialize `op_bound` as a little-endian `u64` right after `max_folds`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let p = self.shape.profile();
        let bounded = p.op_bound != Profile::V1.op_bound;
        let version = if bounded { self.protocol.version() + 2 } else { self.protocol.version() };
        let mut w = Writer::versioned(Kind::LaneKey, version);
        w.u32(p.kappa).u32(p.nc_b).u32(p.max_folds);
        if bounded {
            w.u64(p.op_bound);
        }
        w.u32(self.shape.ell1() as u32).u32(self.shape.ellz() as u32);
        self.summary.write_body(&mut w);
        w.words(self.pp.words()).finish()
    }

    /// The inverse of [`LaneKey::to_bytes`]; the tags are recorded again, not read.
    pub fn from_bytes(bytes: &[u8]) -> Result<LaneKey, FormatError> {
        Self::from_protocol_bytes(LaneProtocol::V1, bytes)
    }

    /// Decode a verifier key under the protocol selected by the caller.
    pub fn from_protocol_bytes(protocol: LaneProtocol, bytes: &[u8]) -> Result<Self, FormatError> {
        let (mut r, version) = Reader::header(bytes, Kind::LaneKey)?;
        let bounded = if version == protocol.version() {
            false
        } else if version == protocol.version() + 2 {
            true
        } else {
            return Err(FormatError::Version(version));
        };
        let mut profile = Profile::V1.with_kappa(r.u32()?).with_nc_b(r.u32()?).with_max_folds(r.u32()?);
        if bounded {
            let op_bound = r.u64()?;
            if op_bound == Profile::V1.op_bound {
                return Err(FormatError::Invalid);
            }
            profile.op_bound = op_bound;
        }
        let (ell1, ellz, s, n_terms) = (r.u32()?, r.u32()?, r.u32()?, r.u32()?);
        let rows = ell1.checked_add(pgl_arith::LOG_SLOTS as u32).filter(|&l| l < usize::BITS).ok_or(FormatError::Invalid)?;
        if ellz >= usize::BITS {
            return Err(FormatError::Invalid);
        }
        let body = CcsSummary::read_body(&mut r, s, n_terms)?;
        let pp = r.words(4)?;
        r.end()?;
        let summary = CcsSummary::unpadded(1 << rows, 1 << ellz, body.public, body.terms, body.state_width).map_err(|_| FormatError::Invalid)?;
        let pp = PpDigest::from_words([pp[0], pp[1], pp[2], pp[3]]);
        LaneKey::new_for_protocol(summary, &profile, pp, protocol).map_err(|_| FormatError::Invalid)
    }
}

/// What one step on the lane cube sends: its output state `s_out`, the fresh commitment, and the
/// proof's bytes (`encodeStackProof` at `kl = kh`, plus four trailing canonical LE8 DR-041 nonce
/// words on bounded-nonce profiles), a light step's body. The input of [`verify_lane`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaneBundle(Body, LaneProtocol);

impl LaneBundle {
    pub fn new(output_state: Vec<Fq>, fresh: Commitment, proof: Vec<u8>) -> LaneBundle {
        Self::for_protocol(LaneProtocol::V1, output_state, fresh, proof)
    }
    /// Assemble a step bundle for the protocol selected by the verifier's trusted key.
    pub fn for_protocol(protocol: LaneProtocol, output_state: Vec<Fq>, fresh: Commitment, proof: Vec<u8>) -> Self {
        LaneBundle(Body { state: output_state, fresh, proof }, protocol)
    }
    /// The step's output state `s_out`: the next step's input state.
    pub fn output_state(&self) -> &[Fq] {
        &self.0.state
    }
    pub fn fresh(&self) -> &Commitment {
        &self.0.fresh
    }
    /// The proof's bytes: Lean's `encodeStackProof` at `kl = kh`, followed by four canonical
    /// little-endian DR-041 nonce words (`32` bytes) on bounded-nonce profiles (`5,824 + 32 =
    /// 5,856` bytes at `key28`).
    pub fn proof(&self) -> &[u8] {
        &self.0.proof
    }
    /// Versioned canonical bytes, wire kind 13: the header, then the body as a light step's.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.0.to_bytes(Kind::LaneBundle, self.1.version())
    }
    /// The inverse, under `key`: `w` canonical words, κ ring elements and exactly
    /// [`LaneKey::proof_len`] bytes. The proof's words are the verifier's to check.
    pub fn from_bytes(key: &LaneKey, bytes: &[u8]) -> Result<LaneBundle, FormatError> {
        Body::from_bytes(key.shape(), Kind::LaneBundle, key.protocol.version(), key.proof_len(), bytes).map(|body| LaneBundle(body, key.protocol))
    }
    /// The body alone, as the lane IVC's final proof embeds it.
    pub(crate) fn write(&self, w: &mut Writer) {
        self.0.write(w);
    }
    /// The body alone under `key`, the lane proof's length.
    pub(crate) fn read(key: &LaneKey, r: &mut Reader<'_>) -> Result<LaneBundle, FormatError> {
        Body::read(key.shape(), key.proof_len(), r).map(|body| LaneBundle(body, key.protocol))
    }
}

#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
mod fixed_tiles;
#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) use fixed_tiles::FixedTileSum;
#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) use fixed_tiles::RINGS as FIXED_TILE_RINGS;
