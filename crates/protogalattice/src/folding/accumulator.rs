//! # The lane accumulator in generator form, its digest and its bytes (`LaneAccC`, `laneAccBytes`, `laneAccPattern`, `laneHash`)
//!
//! The accumulator's multipliers are given by `r_lo = r[..ℓ₀]`, `λ⃗`, the witness claim's weight
//! `μ_0` and the matrix claims' dense vectors `K_l ∈ E^N` ([`LaneGenerators`]).
//!
//! **Bytes.** [`LaneAccumulator`] is wire kind 12: its index (LE4), then `laneAccBytes` as LE8 words,
//! `cm ‖ r ‖ λ⃗ ‖ μ_0 ‖ K ‖ Ŷ ‖ β ‖ e ‖ u`, the digest's order.

use alloc::vec;
use alloc::vec::Vec;

use pgl_arith::{D, E, Fq, Rq, codec};
use pgl_hash::{Record, Role, Tag};

use crate::folding::transcript::bundle::Reject;
use crate::circuit::ccs::shape::StepShape;
use crate::support::wire::{FormatError, Kind, Reader, Writer};
use crate::folding::transcript::schedule::ROWS;
use crate::folding::{LaneKey, LaneProtocol, Multiplier, T, claims, ell2};

/// The generators of a lane accumulator's multipliers beside `r_lo`, its carried point's first ℓ₀
/// coordinates: `λ⃗ ∈ E^{ℓ₂}`, `μ_0 ∈ E` and `K ∈ (E^N)^s`. `G = stackCf(laneCf(r_lo, μ_0, K), λ⃗)`
/// is a function of them, and every verifier rebuilds it, never takes it from a prover.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaneGenerators {
    pub(super) lam: Vec<E>,
    pub(super) mu0: E,
    pub(super) k: Vec<[E; D]>,
}

impl LaneGenerators {
    pub fn new(lam: Vec<E>, mu0: E, k: Vec<[E; D]>) -> LaneGenerators {
        LaneGenerators { lam, mu0, k }
    }
    /// `λ⃗`, which places reading `k` at `bits(k)`.
    pub fn lam(&self) -> &[E] {
        &self.lam
    }
    /// `μ_0`, the weight of the accumulator's reading on the witness claim, `μ_0 ct(ê(r_lo) · X_0)`.
    pub fn mu0(&self) -> E {
        self.mu0
    }
    /// `K_l`, the accumulator's reading of matrix claim `l + 1`, `Σ_t K_{l,t} X_{l+1,t}`.
    pub fn k(&self) -> &[[E; D]] {
        &self.k
    }
}

/// An accumulator on the lane cube in generator form, `(cm, r, λ⃗, μ_0, K, Ŷ, β, e, u)`
/// (`LaneAccC`): the commitment, its carried point `r ∈ E^{ℓ₀+ℓ₁}`, the generators of its
/// multipliers, its one claim `Ŷ` at `r` by its two coordinates, `β ∈ R_q^t` and `e` of the
/// relaxation, and the slack `u`. Public. A witness `w` satisfies it when `A w = cm`, `‖w‖∞` is
/// within the bound and `Σ_a pow_a(β) row_a = e` over the stacked rows
/// `row_a = coord_a(Σ_l G_l · X_l(u, w)) − Ŷ_a` at `r` (`LaneAccRel`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaneAccInstance {
    pub(super) cm: Vec<Rq>,
    pub(super) r: Vec<E>,
    pub(super) generators: LaneGenerators,
    pub(super) y: Vec<Rq>,
    pub(super) beta: Vec<Rq>,
    pub(super) e: Rq,
    pub(super) u: Rq,
}

impl LaneAccInstance {
    /// An instance from its parts. Its sizes are checked against a shape when an accumulator is
    /// made of it ([`LaneAccumulator::new`]): κ ring elements, `ℓ₀ + ℓ₁` elements of E, the
    /// generators' `ℓ₂` and `s`, `ν = 2` and `t = 1` ring elements.
    pub fn new(cm: Vec<Rq>, r: Vec<E>, generators: LaneGenerators, y: Vec<Rq>, beta: Vec<Rq>, e: Rq, u: Rq) -> LaneAccInstance {
        LaneAccInstance { cm, r, generators, y, beta, e, u }
    }

    /// `laneInitAcc`: every entry 0. With witness 0 it holds at bound 0 (`laneInitAcc_valid`).
    pub(crate) fn zero(shape: &StepShape) -> LaneAccInstance {
        let generators = LaneGenerators { lam: vec![E::ZERO; ell2(shape)], mu0: E::ZERO, k: vec![[E::ZERO; D]; shape.s()] };
        LaneAccInstance {
            cm: vec![Rq::ZERO; shape.kappa()],
            r: vec![E::ZERO; shape.ell()],
            generators,
            y: vec![Rq::ZERO; ROWS],
            beta: vec![Rq::ZERO; T],
            e: Rq::ZERO,
            u: Rq::ZERO,
        }
    }

    pub fn cm(&self) -> &[Rq] {
        &self.cm
    }
    /// The carried point `r ∈ E^{ℓ₀+ℓ₁}`, at which `Ŷ` holds.
    pub fn r(&self) -> &[E] {
        &self.r
    }
    pub fn generators(&self) -> &LaneGenerators {
        &self.generators
    }
    /// The stacked claim `Ŷ`, its coordinates in E's basis `1, u`.
    pub fn y(&self) -> &[Rq] {
        &self.y
    }
    pub fn beta(&self) -> &[Rq] {
        &self.beta
    }
    pub fn e(&self) -> &Rq {
        &self.e
    }
    pub fn u(&self) -> &Rq {
        &self.u
    }

    /// The multipliers `G_0, …, G_s` of the generators
    /// (`stackCfC bits (laneCfOfC r_lo μ_0 K) λ⃗`), with `r_lo` the carried point's first ℓ₀
    /// coordinates.
    pub(crate) fn multipliers(&self) -> Vec<Multiplier> {
        let g = &self.generators;
        claims::reads::Readings::new(&self.r[..pgl_arith::LOG_SLOTS], g.mu0, &g.k).multipliers(&g.lam)
    }

    /// The sizes match `shape`: O(1).
    pub(crate) fn fits(&self, shape: &StepShape) -> bool {
        let g = &self.generators;
        (self.cm.len(), self.r.len(), g.lam.len(), g.k.len(), self.y.len(), self.beta.len()) == (shape.kappa(), shape.ell(), ell2(shape), shape.s(), ROWS, T)
    }

    /// `(κ + ν + t + 2)·64 + 2(ℓ₀ + ℓ₁) + 2(ℓ₂ + 1) + 2·64·s`: the words of `laneAccBytes`, 1,978 at
    /// v1 (`2^19`, κ = 17, computed).
    pub(crate) fn word_count(shape: &StepShape) -> usize {
        (shape.kappa() + ROWS + T + 2) * D + 2 * shape.ell() + 2 * (ell2(shape) + 1) + 2 * D * shape.s()
    }

    /// `cm ‖ r ‖ λ⃗ ‖ μ_0 ‖ K ‖ Ŷ ‖ β ‖ e ‖ u` as words (`laneAccBytes`): a ring element as its 64
    /// coefficients, an element of E as its two coordinates, the constant first, and `K` vector by
    /// vector.
    pub(crate) fn words(&self) -> Vec<Fq> {
        self.words_with_claims(&self.y)
    }

    pub(super) fn words_with_claims(&self, claims: &[Rq]) -> Vec<Fq> {
        let g = &self.generators;
        let mut out = codec::to_words(&self.cm);
        for part in [&self.r[..], &g.lam, core::slice::from_ref(&g.mu0)] {
            out.extend(codec::to_words(part));
        }
        for kl in &g.k {
            out.extend(codec::to_words(kl));
        }
        for part in [claims, &self.beta, core::slice::from_ref(&self.e), core::slice::from_ref(&self.u)] {
            out.extend(codec::to_words(part));
        }
        out
    }

    /// The inverse of `words`, read from `r` with every size from `shape`: what a
    /// [`LaneAccumulator`]'s bytes hold. A word `≥ q` is `FormatError::NonCanonical`, and too few
    /// bytes `FormatError::Length`.
    pub(crate) fn read(shape: &StepShape, r: &mut Reader<'_>) -> Result<LaneAccInstance, FormatError> {
        Self::read_with_claims(shape, r, ROWS)
    }

    pub(super) fn read_with_claims(shape: &StepShape, r: &mut Reader<'_>, claim_count: usize) -> Result<LaneAccInstance, FormatError> {
        let cm = r.rings(shape.kappa())?;
        let mut es = |n: usize| r.words(2 * n).map(|w| codec::from_words::<E>(&w));
        let (point, lam, mu0) = (es(shape.ell())?, es(ell2(shape))?, es(1)?[0]);
        let k = (0..shape.s()).map(|_| es(D).map(|v| <[E; D]>::try_from(v).expect("64 elements of E"))).collect::<Result<_, _>>()?;
        let mut y = r.rings(claim_count)?;
        y.resize(ROWS, Rq::ZERO);
        let beta = r.rings(T)?;
        let (e, u) = (r.rings(1)?[0], r.rings(1)?[0]);
        Ok(LaneAccInstance { cm, r: point, generators: LaneGenerators { lam, mu0, k }, y, beta, e, u })
    }
}

/// **The lane accumulator digest's schedule** (`laneAccPattern`, `laneHash`'s digest): one absorb
/// `acc/instance` of the instance's words, then one request `acc/digest` of 4 field elements.
/// Under `Record` for the tag and under `Hash` for the digest.
pub(crate) fn digest_schedule<R: Role>(r: &mut R, shape: &StepShape, acc: &LaneAccInstance) -> [Fq; 4] {
    r.absorb::<Fq>("acc/instance", LaneAccInstance::word_count(shape), &[&acc.words()]);
    let d = r.squeeze::<Fq>("acc/digest", 4);
    [d[0], d[1], d[2], d[3]]
}

/// `laneAccPattern`, recorded.
pub(crate) fn record_acc(shape: &StepShape) -> Record {
    let mut rec = Record::new();
    let _ = digest_schedule(&mut rec, shape, &LaneAccInstance::zero(shape));
    rec
}

/// A step verifier's running state on the lane cube: an instance in generator form, its fold index
/// and its digest under the key's lane accumulator tag, computed once.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaneAccumulator {
    pub(super) instance: LaneAccInstance,
    pub(super) index: u32,
    pub(super) digest: [Fq; 4],
    pub(super) tag: Tag,
    pub(super) protocol: LaneProtocol,
}

impl LaneAccumulator {
    /// `laneInitAcc` at fold index 0.
    pub fn initial(key: &LaneKey) -> LaneAccumulator {
        LaneAccumulator::new(key, 0, LaneAccInstance::zero(key.shape())).expect("the zero instance has the shape's sizes")
    }

    /// An accumulator at `index`, with its digest under `key`'s lane accumulator tag, or
    /// `AccumulatorShape` when the instance does not have the key's sizes.
    pub fn new(key: &LaneKey, index: u32, mut instance: LaneAccInstance) -> Result<LaneAccumulator, Reject> {
        if !instance.fits(key.shape()) {
            return Err(Reject::AccumulatorShape);
        }
        key.protocol.canonicalize(&mut instance);
        let mut digest = [Fq::ZERO; 4];
        pgl_hash::duplex::hash(key.tags.acc(), &key.protocol.words(&instance), &mut digest);
        Ok(LaneAccumulator { instance, index, digest, tag: key.tags.acc(), protocol: key.protocol })
    }

    pub(crate) fn words(&self) -> Vec<Fq> {
        self.protocol.words(&self.instance)
    }

    pub(crate) fn protocol(&self) -> LaneProtocol {
        self.protocol
    }

    pub fn instance(&self) -> &LaneAccInstance {
        &self.instance
    }
    pub fn index(&self) -> u32 {
        self.index
    }
    /// The 4 elements the next statement absorbs as `acc/digest`.
    pub fn digest(&self) -> &[Fq; 4] {
        &self.digest
    }

    /// Made under `key`: its tag and sizes are `key`'s.
    #[cfg(any(feature = "prover", feature = "compress"))]
    pub(crate) fn belongs_to(&self, key: &LaneKey) -> bool {
        self.tag == key.tags.acc() && self.instance.fits(key.shape())
    }

    /// Versioned canonical bytes, wire kind 12: the index (LE4), then the instance's words in the
    /// digest's order (`laneAccBytes`). The digest is recomputed on decode.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Writer::versioned(Kind::LaneAccumulator, self.protocol.version());
        w.u32(self.index).words(&self.words());
        w.finish()
    }

    /// The inverse of [`LaneAccumulator::to_bytes`], under `key`.
    pub fn from_bytes(key: &LaneKey, bytes: &[u8]) -> Result<LaneAccumulator, FormatError> {
        let mut r = Reader::versioned(bytes, Kind::LaneAccumulator, key.protocol.version())?;
        let index = r.u32()?;
        let instance = key.protocol.read(key.shape(), &mut r)?;
        r.end()?;
        LaneAccumulator::new(key, index, instance).map_err(|_| FormatError::Length)
    }
}
