//! # A step's shape: every size, derived once and validated once
//!
//! Shapes are runtime data because the application, and with it ℓ₁, s, the CCS degree and the
//! state width, is chosen at runtime (Starstream builds one relation per batch size, chosen at run
//! time). `StepShape::new` is the only constructor. It checks every invariant below once, and
//! afterwards an invalid shape cannot be represented: fields are private, nothing mutates them,
//! and every derived size is a method computed from the stored parameters, never a second stored
//! copy (per *derive instead of sync*).
//!
//! Every module reads sizes from here: the schedules (so the tag and the proof length), the
//! codec, the sum-check, the fold, the kernels. The sum-check runs over the cube of `ℓ = ℓ₀ + ℓ₁`
//! variables, `ℓ₀ = 6` for the coefficient slots and `ℓ₁` for the witness's `2^ℓ₁` ring
//! elements. DR-030's lane cube puts the CCS's rows on all of it: `2^(ℓ₀+ℓ₁)` rows, one a lane,
//! and `2^ℓz` columns, each on its span of lanes, so every round, a coefficient bit's or a
//! position bit's, has `kh = max(2b, deg + 1)` elements of E. Grounding's symbol collisions (`b`,
//! `n`, `t`, `d` and `u` each have two or three meanings) are resolved by name here, once.

use core::cmp::max;

use pgl_arith::{B_C, D, LOG_SLOTS, Q};

use crate::circuit::ccs::CcsSummary;

/// `T = B_C·N = 128`: `‖c x‖∞ ≤ ‖c‖₁‖x‖∞ ≤ T‖x‖∞` in `X^64 + 1` for every challenge
/// `c ∈ C = [−2, 2]^64` (`Params.v1.T`, `negaOpNorm_le_of_mem`).
const T: u64 = B_C * D as u64;

/// The parameters that do not come from the application: v1's profile. Construct from
/// [`Profile::V1`] and the `with_*` methods (the struct is `#[non_exhaustive]`).
///
/// There is no `t` and no fold degree here: the stacked fold's `t` is 1 (`folding::transcript::schedule::T`), and
/// DR-015's fold has degree 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Profile {
    /// κ, the Ajtai rank.
    pub kappa: u32,
    /// Π_NC's range parameter `b`: coefficients in `[−b + 1, b − 1]`. v1's fresh witness is
    /// ternary, so `b = 2`. (Not `Params.b`, the boot's digit base.)
    pub nc_b: u32,
    /// DR-002's `L`: the most folds an accumulator takes.
    pub max_folds: u32,
}

impl Profile {
    /// v1: κ = 17, DR-030's rank, kept at `2^19` ring elements (DR-033, items 3 and 5), b = 2, L = 64
    /// (`Params.v1`, `v1LaneBase`). Lean emits `F'` for this profile alone
    /// ([`Package::profile`](crate::Package::profile)).
    pub const V1: Profile = Profile { kappa: 17, nc_b: 2, max_folds: 64 };

    pub const fn with_kappa(self, kappa: u32) -> Profile {
        Profile { kappa, ..self }
    }
    pub const fn with_nc_b(self, nc_b: u32) -> Profile {
        Profile { nc_b, ..self }
    }
    pub const fn with_max_folds(self, max_folds: u32) -> Profile {
        Profile { max_folds, ..self }
    }
}

/// Why a profile does not fit an application.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ShapeError {
    /// κ must be in `1..=Profile::V1.kappa`, `1..=17`. Every key records an accumulator of κ ring
    /// elements (512 bytes each), so an unbounded κ from a key's bytes is an unbounded allocation.
    /// No profile in use has a larger κ: v1's is 17, and the vectors' is 2 or 17.
    Kappa(u32),
    /// `b` must be in `1..=Profile::V1.nc_b`. Every key records round messages of `2b` elements of
    /// `E`, so the same holds for `b`. Every profile in use has `b = 2`.
    Range(u32),
    /// `L` must be in `1..=2^16`, since an index is absorbed as one word and must stay small.
    MaxFolds(u32),
    /// A CCS on the lane cube has `2^(ℓ₀+ℓ₁)` rows with `ℓ₁ ≥ 1`, so log₂ of its rows is 7 or more.
    LaneRows(u32),
    /// The witness needs more than 19 position bits under Lean's `V1LaneBindShape`.
    V1LaneWidth(u32),
    /// The front end exceeds the 255 units allowed by Lean's `V1LaneBindShape`.
    V1LaneUnits(u64),
}

/// The validated shape of one step. See the module documentation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepShape {
    // From the application (already validated by `CcsSummary::new` or `CcsSummary::unpadded`).
    ell1: u32,
    ellz: u32,
    s: u32,
    degree: u32,
    w: u32,
    // From the profile.
    kappa: u32,
    b: u32,
    max_folds: u32,
}

impl StepShape {
    /// The shape of DR-030's step on the lane cube, for the application `ccs` with its rows padded
    /// to the lanes (`CcsSummary::pad_rows`): `2^(ℓ₀+ℓ₁)` rows, one a lane of the witness's `2^ℓ₁`
    /// ring elements, and `2^ℓz` columns, under `profile`, or why they do not fit.
    pub(crate) fn new(ccs: &CcsSummary, profile: &Profile) -> Result<StepShape, ShapeError> {
        let rows = ccs.log_rows();
        let ell1 = rows.checked_sub(LOG_SLOTS as u32).filter(|&l| l >= 1).ok_or(ShapeError::LaneRows(rows))?;
        if !(1..=Profile::V1.kappa).contains(&profile.kappa) {
            return Err(ShapeError::Kappa(profile.kappa));
        }
        if !(1..=Profile::V1.nc_b).contains(&profile.nc_b) {
            return Err(ShapeError::Range(profile.nc_b));
        }
        if profile.max_folds == 0 || profile.max_folds > 1 << 16 {
            return Err(ShapeError::MaxFolds(profile.max_folds));
        }
        let shape = StepShape {
            ell1,
            ellz: ccs.log_cols(),
            s: ccs.s(),
            degree: ccs.degree(),
            w: ccs.state_width(),
            kappa: profile.kappa,
            b: profile.nc_b,
            max_folds: profile.max_folds,
        };
        if *profile == Profile::V1 {
            if ell1 > 19 {
                return Err(ShapeError::V1LaneWidth(ell1));
            }
            let lane_units = 2 + shape.ell() as u64 + shape.ell0() as u64 + shape.kh() as u64 * shape.ell() as u64;
            let units = lane_units + crate::folding::ell2(&shape) as u64;
            if units > 255 {
                return Err(ShapeError::V1LaneUnits(units));
            }
        }
        Ok(shape)
    }

    /// The profile this shape was made with (for the verifier key's canonical bytes).
    pub(crate) fn profile(&self) -> Profile {
        Profile::V1.with_kappa(self.kappa).with_nc_b(self.b).with_max_folds(self.max_folds)
    }

    // --- From the application -------------------------------------------------------------

    /// ℓ₁: log₂ of the witness's ring elements, the position bits of the cube.
    pub fn ell1(&self) -> usize {
        self.ell1 as usize
    }
    /// ℓz: log₂ of the CCS's columns.
    pub fn ellz(&self) -> usize {
        self.ellz as usize
    }
    /// s: the number of CCS matrices.
    pub fn s(&self) -> usize {
        self.s as usize
    }
    /// The CCS degree, max |S_j|.
    pub fn degree(&self) -> usize {
        self.degree as usize
    }
    /// DR-014's state width `w`, with `2w < m`: the statement absorbs `2w` public values,
    /// `s_in` then `s_out` (`pgl/state`), when `w > 0`.
    pub fn state_width(&self) -> usize {
        self.w as usize
    }
    /// `m = 2^ℓ₁`: the witness length in ring elements, whose `64 m` lanes are the CCS's rows
    /// (DR-030).
    pub fn m(&self) -> usize {
        1 << self.ell1
    }

    // --- The merged sum-check (DR-015, section 2) ----------------------------------------------

    /// ℓ₀ = 6: the cube's bits that index a coefficient, `2^6 = D`.
    pub fn ell0(&self) -> usize {
        LOG_SLOTS
    }
    /// ℓ = ℓ₀ + ℓ₁: the sum-check's round count, and log₂ of the CCS's rows. Rounds `0..ℓ₀` bind a
    /// coefficient bit, the rest a position bit.
    pub fn ell(&self) -> usize {
        LOG_SLOTS + self.ell1()
    }
    /// Π_NC's `b`: `NC` has degree `2b − 1`.
    pub fn b(&self) -> usize {
        self.b as usize
    }
    /// `kh = max(2b, deg + 1)`: every round's degree and message length (the linear coefficient
    /// dropped). `F` depends on a coefficient bit, since the rows are the lanes, so a coefficient
    /// round has a position round's degree, DR-027's `kl` at `kl = kh` (DR-030, section 3).
    pub fn kh(&self) -> usize {
        max(2 * self.b(), self.degree() + 1)
    }

    // --- The accumulator and the fold ----------------------------------------------------------

    pub fn kappa(&self) -> usize {
        self.kappa as usize
    }
    /// `2(s + 1)`: an instance's claims at a point, each as its two coordinates in `E`. Claim `0`
    /// is the witness's own and claim `l + 1` matrix `l`'s. The step reads them, and folds their
    /// stack, `ν = 2` rows (`folding::transcript::schedule::ROWS`).
    pub fn claim_rows(&self) -> usize {
        2 * (self.s() + 1)
    }
    /// DR-002's `L`: the most folds an accumulator takes, and so the most steps of an IVC run
    /// (DR-027, "Dropping the refresh").
    pub fn max_folds(&self) -> u32 {
        self.max_folds
    }

    // --- The 12 parameter words -------------------------------------------------------------

    /// The parameter words hashed into every tag and into the pp digest: **the one derived
    /// function** (decided). Never passed in, so tags are a function of the shape alone:
    /// DR-007's `[q, N, κ, m, n, d, k, ν, L, B, B_C, T]`, as `Params.words`.
    ///
    /// `n = sν` counts the matrices' claim rows (the witness's `ν` rows are `f_RP`, outside it) and
    /// `d = 1` is their degree (DR-015, section 4); the rest come from the profile and v1's
    /// constants. This reproduces every vector's `params` and `pp_params`, which
    /// `tests::schedule::param_words_match_every_vector` checks.
    pub(crate) fn param_words(&self) -> [u64; 12] {
        [
            Q,
            D as u64,
            self.kappa as u64,
            self.m() as u64,
            2 * self.s() as u64, // n = sν: the matrices' claim rows
            1, // d: the claim rows' degree
            1, // k: one fresh instance per fold
            2, // ν: [E : F_q]
            self.max_folds as u64,
            u64::from(self.b) - 1, // B: the fresh witness's norm, Π_NC's range `[−b + 1, b − 1]`
            B_C,
            T,
        ]
    }

    /// The final check's bound after `folds` folds, `folds · T · (b − 1)`: each honest fold adds at
    /// most `T(b − 1)` to `‖w‖∞` (`laneHonestRun_decide`), 128 at v1, so 384 for golden and
    /// 8192 after 64 folds. The IVC verifier takes `folds` from the run's `n`, never a bound from
    /// its caller. Saturates, which no norm reaches.
    pub fn norm_bound(&self, folds: u32) -> u64 {
        u64::from(folds).saturating_mul(T).saturating_mul(u64::from(self.b) - 1)
    }
}
