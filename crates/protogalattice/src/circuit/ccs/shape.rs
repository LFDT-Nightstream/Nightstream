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

/// `L1_BOUND = B_C·N = 128`: `‖c x‖∞ ≤ ‖c‖₁‖x‖∞ ≤ 128‖x‖∞` in `X^64 + 1` for every challenge
/// `c ∈ C = [−2, 2]^64` (`Params.v1.T`, `negaOpNorm_le_of_mem`).
const L1_BOUND: u64 = B_C * D as u64;

/// The parameters that do not come from the application: v1's and v2's profiles. Construct from
/// [`Profile::V1`] / [`Profile::V2_RADIX7_KEY28`] and the `with_*` methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Profile {
    /// κ, the Ajtai rank.
    pub kappa: u32,
    /// Π_NC's range parameter `b`: coefficients in `[−b + 1, b − 1]`. v1's fresh witness is
    /// ternary (`b = 2`); `V2_RADIX7_KEY28` is balanced base 7 (`b = 4`).
    pub nc_b: u32,
    /// DR-002's `L`: the most folds an accumulator takes.
    pub max_folds: u32,
    /// Operator-norm bound `T` in DR-007's 12 parameter words (`128` for v1; `27` for v2 `key28`
    /// under `BoundedNonceProfile::V2_T27_B8`).
    pub op_bound: u64,
}

impl Profile {
    /// v1: κ = 17, `2^19` ring elements, `b = 2` (ternary), `L = 64`, `T = 128` (`Params.v1`).
    pub const V1: Profile = Profile { kappa: 17, nc_b: 2, max_folds: 64, op_bound: L1_BOUND };

    /// v2 `key28` balanced radix-7 (`Params.v2Key28`): κ = 16 (`ROW_VARS = 4`, Akita `key28`),
    /// `m = 2^18` (`ℓ₁ = 18`), `b = 4` (balanced base-7 digits in `[−3, 3]`, 23 digits per field
    /// element, degree-7 `NC`), `L = 64`, `T = 27` (`v2SamplerT27B8`).
    pub const V2_RADIX7_KEY28: Profile = Profile { kappa: 16, nc_b: 4, max_folds: 64, op_bound: 27 };

    /// Ternary control on `key28` (`Params.v2Key28Ternary`): κ = 16, `m = 2^18`, `b = 2`, `L = 64`, `T = 27`.
    #[cfg(test)]
    pub(crate) const V2_TERNARY_KEY28: Profile = Profile { kappa: 16, nc_b: 2, max_folds: 64, op_bound: 27 };

    /// log₂ of the ring elements of the `key28` profiles: `ℓ₁ = 18` (`m = 2^18`).
    pub const KEY28_LOG_ELEMENTS: u32 = 18;

    /// Admissible Π_NC range parameters `b`: `1` or `2` in radix 3, and `4` in radix 7.
    pub const fn takes_nc_b(b: u32) -> bool {
        matches!(b, 1 | 2 | 4)
    }

    /// Balanced digit radix determined by `b`: `7` for `b = 4`, `3` otherwise.
    pub const fn digit_radix(&self) -> u32 {
        if self.nc_b == Self::V2_RADIX7_KEY28.nc_b { 7 } else { 3 }
    }

    /// Minimum balanced digits in [`Profile::digit_radix`] covering every field element: `41` for
    /// radix 3 (`abs_centre_le_balReach41`) or `23` for radix 7 (`balReach 7 3 23 >= (q - 1)/2`).
    pub const fn field_digits(&self) -> usize {
        if self.digit_radix() == 7 { 23 } else { 41 }
    }

    pub const fn with_kappa(self, kappa: u32) -> Profile {
        Profile { kappa, ..self }
    }
    pub const fn with_nc_b(self, nc_b: u32) -> Profile {
        Profile { nc_b, ..self }
    }
    pub const fn with_max_folds(self, max_folds: u32) -> Profile {
        Profile { max_folds, ..self }
    }
    pub const fn with_op_bound(self, op_bound: u64) -> Profile {
        Profile { op_bound, ..self }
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
    /// `b` must be a supported norm bound (`1` or `2` for balanced ternary, `4` for balanced base-7).
    Range(u32),
    /// `op_bound` must be a supported challenge operator bound (`128` for v1 or `27` for
    /// bounded-nonce Q15).
    OpBound(u64),
    /// `L` must be in `1..=2^16`, since an index is absorbed as one word and must stay small.
    MaxFolds(u32),
    /// A CCS on the lane cube has `2^(ℓ₀+ℓ₁)` rows with `ℓ₁ ≥ 1`, so log₂ of its rows is 7 or more.
    LaneRows(u32),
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
    op_bound: u64,
}

impl StepShape {
    /// The shape of DR-030's step on the lane cube, for the application `ccs` with its rows padded
    /// to the lanes (`CcsSummary::pad_rows`): `2^(ℓ₀+ℓ₁)` rows, one a lane of the witness's `2^ℓ₁`
    /// ring elements, and `2^ℓz` columns, under `profile`, or why they do not fit.
    ///
    /// Note: this raw step-shape constructor validates per-field ranges (`κ ∈ 1..=17`,
    /// `b ∈ {1, 2, 4}`, `op_bound ∈ {27, 128}`) and therefore admits generic/test hybrid
    /// combinations (such as `b = 4` with `op_bound = 128` or `κ = 17` with `op_bound = 27`) that
    /// have no IVC or compression security theorem; production verification gates
    /// (`Package::from_bytes_with_profile`, `compress::verify`, and `compress::verify_key28`)
    /// restrict to the registered profiles (`Profile::V1` and `Profile::V2_RADIX7_KEY28`).
    pub(crate) fn new(ccs: &CcsSummary, profile: &Profile) -> Result<StepShape, ShapeError> {
        let rows = ccs.log_rows();
        let ell1 = rows.checked_sub(LOG_SLOTS as u32).filter(|&l| l >= 1).ok_or(ShapeError::LaneRows(rows))?;
        if !(1..=Profile::V1.kappa).contains(&profile.kappa) {
            return Err(ShapeError::Kappa(profile.kappa));
        }
        if !Profile::takes_nc_b(profile.nc_b) {
            return Err(ShapeError::Range(profile.nc_b));
        }
        if !matches!(profile.op_bound, 27 | 128) {
            return Err(ShapeError::OpBound(profile.op_bound));
        }
        if profile.max_folds == 0 || profile.max_folds > 1 << 16 {
            return Err(ShapeError::MaxFolds(profile.max_folds));
        }
        Ok(StepShape {
            ell1,
            ellz: ccs.log_cols(),
            s: ccs.s(),
            degree: ccs.degree(),
            w: ccs.state_width(),
            kappa: profile.kappa,
            b: profile.nc_b,
            max_folds: profile.max_folds,
            op_bound: profile.op_bound,
        })
    }

    /// The profile this shape was made with (for the verifier key's canonical bytes).
    pub(crate) fn profile(&self) -> Profile {
        Profile::V1
            .with_kappa(self.kappa)
            .with_nc_b(self.b)
            .with_max_folds(self.max_folds)
            .with_op_bound(self.op_bound)
    }

    /// Balanced digit radix of this shape's profile (`7` for `b = 4`, `3` otherwise).
    pub fn digit_radix(&self) -> u32 {
        self.profile().digit_radix()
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
            self.op_bound,
        ]
    }

    /// The bounded-nonce Q15 sampler profile required for this step shape, or `None` for v1's
    /// direct `T = 128` challenge draw.
    pub(crate) fn bounded_nonce_profile(&self) -> Option<pgl_hash::BoundedNonceProfile> {
        match self.op_bound {
            128 => None,
            27 => Some(pgl_hash::BoundedNonceProfile::V2_T27_B8),
            _ => unreachable!("StepShape::new validates op_bound"),
        }
    }

    /// Number of trailing nonce words carried by a step proof (`0` for v1, `4` for bounded-nonce
    /// profiles: `σ`, `δ`, `α_F`, `c`).
    pub(crate) fn bounded_nonce_words(&self) -> usize {
        if self.bounded_nonce_profile().is_some() { 4 } else { 0 }
    }

    /// The final check's `L_∞` bound after `folds` folds, `folds · 128 · (b − 1)`: every challenge
    /// `c ∈ [−2, 2]^64` has `‖c‖₁ ≤ 128`, so each honest fold adds at most `128 (b − 1)` to `‖w‖∞`
    /// (`8,192` for v1 at 64 folds; `24,576` for `V2_RADIX7_KEY28` at 64 folds).
    pub fn norm_bound(&self, folds: u32) -> u64 {
        u64::from(folds).saturating_mul(L1_BOUND).saturating_mul(u64::from(self.b) - 1)
    }
}
