//! # The secret/public boundary
//!
//! `Secret<T>` wraps every value derived from the witness before it is sent or committed.
//! It has the arithmetic,
//! delegating to `pgl-arith`'s branchless operations, so kernels compute *on* secrets; it is defined
//! here, inside `crate::support::backend`, so this visibility rule holds:
//!
//! * [`Secret::new`] classifies, and anyone may call it. Classifying public data (a challenge, a
//!   key entry) to combine it with secrets is free.
//! * `expose` is visible only inside `crate::support::backend`, where a device backend's upload is staged
//!   (`LaneInputs::stage_assignment`, `Upload::stage`). Protocol modules, prover math and the CPU
//!   kernels cannot read a raw secret; the `ct_boundary` test also pins the call sites.
//! * `declassify` is crate-private and takes a [`Reason`]. `Reason` is the complete list of what
//!   v1 reveals. `tests/ct_boundary.rs` holds the allowlist of (reason, file, function) and fails
//!   on any other call site, so a new crossing needs an edit there, in review.
//!
//! There is no `PartialEq`, `Ord`, `Hash` or value-printing `Debug`; comparisons are `ct_eq`
//! returning `Secret<Choice>`. A kernel that takes `&[Secret<Rq>]` has nothing to compare a
//! coefficient with, so the ternary-commit shortcut (skip on 0, add on 1, subtract on −1) cannot be
//! written. Buffers of secrets are [`SecretVec`], wiped with `zeroize` on drop (spare capacity
//! included); register and stack temporaries are not.
//!
//! v1 is not zero-knowledge: the messages reveal linear functions of the witness. This boundary
//! keeps side channels from revealing more than that.

use alloc::vec::Vec;
use core::fmt;
use core::ops::{Add, BitAnd, Deref, DerefMut, Mul, Neg, Sub};

use pgl_arith::rq::{Toom8Pieces, Toom8Products};
use pgl_arith::{Challenge, D, E, Fq, Pieces, Products, Q, Ring, Rq, codec};
use subtle::{Choice, ConstantTimeEq, ConstantTimeGreater};
use zeroize::Zeroize;

/// Runs `f` with ARM's data-independent timing (DIT) on for the calling thread, and restores the
/// previous state after; elsewhere it only runs `f`. Without DIT an Apple M5 Pro timed sparse
/// 0/1 witnesses apart from random ones in DR-027's encoding and `commit`. DIT shrank that gap, at
/// 4.8% of a proving step, but the dudect test still failed in some runs (`crates/DESIGN.md`, open
/// question 8).
pub(crate) fn with_dit<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "aarch64")]
    let dit = aarch64_dit::Dit::init();
    #[cfg(target_arch = "aarch64")]
    let _guard = dit.enable();
    f()
}

/// A secret value. See the module documentation.
#[derive(Clone, Copy, Default)]
#[repr(transparent)]
pub struct Secret<T>(T);

/// `Default` is zero for `Fq`, `E` and `Rq`, so a volatile write of the default wipes a secret.
impl<T: Copy + Default> zeroize::DefaultIsZeroes for Secret<T> {}

/// Every point at which v1 makes a secret-derived value public. Read this enum to audit the
/// leakage surface; `tests/ct_boundary.rs` maps each reason to its allowed call sites.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reason {
    /// A commitment: the fresh `A·w₁`, absorbed into the statement.
    Commitment,
    /// The step's public state `x = (s_in, s_out)`, the assignment's columns `1..=2w`: public by
    /// definition (DR-014), absorbed into the statement, and `s_out` sent in the bundle. A run
    /// compares `s_in` with its current state before proving.
    PublicState,
    /// A sum-check round's evaluations, sent as coefficients: compressed by the step, whole by the
    /// compression's fresh sum-check.
    RoundMessage,
    /// What the step sends of the claims at the sum-check's point, the fresh input's
    /// (Π_NC's `ŷ'` and Π_CCS's `D'_l`) and the accumulator's, at two sites: each instance's
    /// `s + 2` readings `v_k`, then its stacked claim `Ŷ`, all linear in its claims, which stay
    /// secret. And the compressed final proof's named values: each claim's claims at its point,
    /// `U_n`'s that its run carried and the last fresh instance's at its fresh sum-check's end
    /// point, without column 0's term (`compress::claim::at_zero`).
    Claims,
    /// The final check's one bit.
    Verdict,
    /// Whether an application's `execute` gives an assignment that satisfies every row of its
    /// block, a `StepCircuit`'s or a `LeanBlock`'s: one bit, to the caller who supplied the inputs.
    Satisfied,
    /// The prover's own state, written out for storage (`LaneRunState::export_witness`), the
    /// final proof's witness, which v1 reveals (DR-002), and the compression's witnesses, `U_n`'s
    /// and the last fresh instance's, which Akita commits and opens (`compress::prover::commit`).
    Export,
    /// An IVC step's next state `z_{i+1}`, the application's output columns `w+1..=2w` from its
    /// `execute`: the run's public state, which `F'`'s input slot holds, the state
    /// hash absorbs, and the IVC verifier is given as `zn` after the last step (DR-018).
    NextState,
    /// A whole memory run's claim, its final timestamp's word and its final memory root
    /// (`RunWitness::public`, Lean `WholeRun.Statement`): the verifier hashes them with the final
    /// state and `D_init` into the close's output (`whole_run_checks`, `claimWords`).
    RunClaim,
}

impl<T> Secret<T> {
    /// Classify a value.
    pub const fn new(value: T) -> Secret<T> {
        Secret(value)
    }

    /// The value, for staging a device upload. Visible only inside `crate::support::backend`.
    pub(in crate::support::backend) fn expose(&self) -> &T {
        &self.0
    }

    /// Make the value public, at one of the points `Reason` names.
    pub(crate) fn declassify(self, why: Reason) -> T {
        let _ = why;
        self.0
    }
}

/// Classify, as [`Secret::new`]: so generic code over `T: Ring + From<Rq>` lifts public ring
/// elements into the prover's secrets and into the IVC verifier's plain `Rq` alike.
impl<T> From<T> for Secret<T> {
    fn from(value: T) -> Secret<T> {
        Secret(value)
    }
}

impl<T> fmt::Debug for Secret<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Secret(..)")
    }
}

// --- Arithmetic: secret ∘ secret, secret ∘ public, public ∘ secret, all secret out ----------------

impl<T: Ring> Add for Secret<T> {
    type Output = Secret<T>;
    fn add(self, rhs: Secret<T>) -> Secret<T> {
        Secret(self.0 + rhs.0)
    }
}
impl<T: Ring> Sub for Secret<T> {
    type Output = Secret<T>;
    fn sub(self, rhs: Secret<T>) -> Secret<T> {
        Secret(self.0 - rhs.0)
    }
}
impl<T: Ring> Mul for Secret<T> {
    type Output = Secret<T>;
    fn mul(self, rhs: Secret<T>) -> Secret<T> {
        Secret(self.0 * rhs.0)
    }
}
impl<T: Ring> Neg for Secret<T> {
    type Output = Secret<T>;
    fn neg(self) -> Secret<T> {
        Secret(-self.0)
    }
}
impl<T: Ring> Add<T> for Secret<T> {
    type Output = Secret<T>;
    fn add(self, rhs: T) -> Secret<T> {
        Secret(self.0 + rhs)
    }
}
impl<T: Ring> Sub<T> for Secret<T> {
    type Output = Secret<T>;
    fn sub(self, rhs: T) -> Secret<T> {
        Secret(self.0 - rhs)
    }
}
impl<T: Ring> Mul<T> for Secret<T> {
    type Output = Secret<T>;
    fn mul(self, rhs: T) -> Secret<T> {
        Secret(self.0 * rhs)
    }
}

/// Public on the left, secret on the right (`A_ij · w_j`, `c · w₁`). One macro, three types: the
/// generic form is forbidden by the orphan rules.
macro_rules! public_left {
    ($($t:ty),*) => {$(
        impl Mul<Secret<$t>> for $t {
            type Output = Secret<$t>;
            fn mul(self, rhs: Secret<$t>) -> Secret<$t> { Secret(self * rhs.0) }
        }
        impl Add<Secret<$t>> for $t {
            type Output = Secret<$t>;
            fn add(self, rhs: Secret<$t>) -> Secret<$t> { Secret(self + rhs.0) }
        }
        impl Sub<Secret<$t>> for $t {
            type Output = Secret<$t>;
            fn sub(self, rhs: Secret<$t>) -> Secret<$t> { Secret(self - rhs.0) }
        }
    )*};
}
public_left!(Fq, E, Rq);

/// So `fold_table` and `folding::decide::equation` run on secrets with the same code as on public
/// values.
impl<T: Ring> Ring for Secret<T> {
    fn zero() -> Secret<T> {
        Secret(T::zero())
    }
    fn one() -> Secret<T> {
        Secret(T::one())
    }
    fn from_fq(c: Fq) -> Secret<T> {
        Secret(T::from_fq(c))
    }
    fn times(&self, k: u64) -> Secret<T> {
        Secret(self.0.times(k))
    }
}

// --- The value-shaped operations, written branchless once ----------------------------------------

#[derive(Default)]
pub(crate) struct ResidualBits(u64);

impl ResidualBits {
    #[inline(always)]
    pub(crate) fn include(&mut self, residual: Secret<Fq>) {
        self.0 |= residual.0.get();
    }

    #[inline(always)]
    pub(crate) fn include_bit(&mut self, value: Secret<Fq>) {
        self.0 |= value.0.get() >> 1;
    }

    pub(crate) fn satisfied(self) -> Secret<Choice> {
        Secret(self.0.ct_eq(&0))
    }
}

impl Secret<Fq> {
    /// Apply the fixed-round native permutation without releasing any sponge lanes.
    pub(crate) fn permute_sponge(state: &mut [Self; pgl_hash::poseidon2::WIDTH]) {
        let mut words = state.map(|lane| lane.0);
        pgl_hash::poseidon2::permute(&mut words);
        *state = words.map(Secret);
    }

    /// DR-030's digits of a column of `width` lanes (`encodeLaneC`): the first `min(width, 64)` of
    /// DR-010's balanced ternary digits `d_t ∈ {−1, 0, 1}` of `c = centre(z)`, as residues, zero
    /// after them, and whether `c` does not fit, `1` when the rest `(c − Σ_{i<width} d_i 3^i) / 3^width`
    /// is not 0 and `0` when it is. A value that fits has Lean's digits (`balDigits 3 1 width`,
    /// which clamps only a value that does not), since balanced ternary is unique on
    /// `|c| ≤ (3^width − 1)/2`. `|c| ≤ (q − 1)/2 ≤ (3^41 − 1)/2`, so from 41 digits every value
    /// fits, and v1's layout gives a column 41.
    ///
    /// Widths below 41 use exact division by 3 one digit at a time. Wider columns extract
    /// ordinary base-3 digits of `|c| + (3^40 − 1)/2` in five chunks. The offset adds one to
    /// each of the low 40 balanced digits. The quotient is the top digit, 0 or 1, since
    /// `|c| + (3^40 − 1)/2 < 2 · 3^40`. Then all digits take the sign of `c`.
    pub fn lane_digits(self, width: usize) -> ([Secret<Fq>; D], Secret<Fq>) {
        let mut c = self.0.centre();
        let mut digits = [Secret(Fq::ZERO); D];
        if width >= 41 {
            const CHUNK_BASE: u64 = 3u64.pow(8);
            let sign = c >> 63;
            let mut value = c.unsigned_abs() + (3u64.pow(40) - 1) / 2;
            let signed = |digit: i64| Secret(Fq::from_i64((digit ^ sign) - sign));
            for block in digits[..40].as_chunks_mut::<8>().0 {
                let part = (value % CHUNK_BASE) as u16;
                value /= CHUNK_BASE;
                let at = |place: u16| signed(i64::from(part / place % 3) - 1);
                *block = [at(1), at(3), at(9), at(27), at(81), at(243), at(729), at(2187)];
            }
            digits[40] = signed(value as i64);
            return (digits, Secret(Fq::ZERO));
        }
        for d in &mut digits[..width.min(D)] {
            *d = Secret(Fq::from_i64(ternary_step(&mut c)));
        }
        let outside = ((c | c.wrapping_neg()) as u64) >> 63;
        (digits, Secret(Fq::reduce(outside)))
    }

    /// [`Secret::lane_digits`] in the balanced radix `radix` (`3` for ternary, `7` for balanced
    /// base-7 digits in `[−3, 3]`, where 23 digits cover every element of `F_q`).
    pub fn lane_digits_radix(self, width: usize, radix: u32) -> ([Secret<Fq>; D], Secret<Fq>) {
        assert!(matches!(radix, 3 | 7), "unsupported digit radix {radix}");
        if radix == 3 {
            return self.lane_digits(width);
        }
        let mut c = self.0.centre();
        let mut digits = [Secret(Fq::ZERO); D];
        for d in &mut digits[..width.min(D)] {
            *d = Secret(Fq::from_i64(septenary_step(&mut c)));
        }
        let outside = ((c | c.wrapping_neg()) as u64) >> 63;
        (digits, Secret(Fq::reduce(outside)))
    }

    /// [`Secret::single_lane_digit`] in the balanced radix `radix`.
    pub(crate) fn single_lane_digit_radix(self, radix: u32) -> (Secret<Fq>, Secret<Fq>) {
        assert!(matches!(radix, 3 | 7), "unsupported digit radix {radix}");
        if radix == 3 {
            return self.single_lane_digit();
        }
        let mut c = self.0.centre();
        let digit = Secret(Fq::from_i64(septenary_step(&mut c)));
        let outside = ((c | c.wrapping_neg()) as u64) >> 63;
        (digit, Secret(Fq::reduce(outside)))
    }

    /// [`Secret::outside_span`] in the balanced radix `radix`: whether `|centre(z)|` exceeds
    /// `(radix^width − 1)/2`.
    pub(crate) fn outside_span_radix(self, width: usize, radix: u32) -> Secret<Fq> {
        assert!(matches!(radix, 3 | 7), "unsupported digit radix {radix}");
        if radix == 3 {
            return self.outside_span(width);
        }
        let outside = REACH7.get(width).map_or(0, |bound| self.0.abs_centre().ct_gt(bound).unwrap_u8());
        Secret(Fq::reduce(u64::from(outside)))
    }

    /// The low balanced ternary digit and its one-column fit flag.
    pub(crate) fn single_lane_digit(self) -> (Secret<Fq>, Secret<Fq>) {
        let mut c = self.0.centre();
        let digit = Secret(Fq::from_i64(ternary_step(&mut c)));
        let outside = ((c | c.wrapping_neg()) as u64) >> 63;
        (digit, Secret(Fq::reduce(outside)))
    }

    /// Whether `|centre(z)|` exceeds the public span's reach, `(3^width − 1)/2`.
    pub(crate) fn outside_span(self, width: usize) -> Secret<Fq> {
        const REACH: [u64; 41] = {
            let mut reach = [0; 41];
            let mut i = 1;
            while i < reach.len() {
                reach[i] = 3 * reach[i - 1] + 1;
                i += 1;
            }
            reach
        };
        let outside = REACH.get(width).map_or(0, |bound| self.0.abs_centre().ct_gt(bound).unwrap_u8());
        Secret(Fq::reduce(u64::from(outside)))
    }

    /// The canonical field word is 0 or 1 precisely when all its upper bits are zero.
    pub(crate) fn is_bit(self) -> Secret<Choice> {
        Secret((self.0.get() >> 1).ct_eq(&0))
    }

    /// Constant-time equality with a public field element.
    pub fn ct_eq(&self, public: Fq) -> Secret<Choice> {
        Secret(self.0.get().ct_eq(&public.get()))
    }
}

impl<const N: usize> Secret<[Secret<E>; N]> {
    pub(crate) fn entries(&self) -> &[Secret<E>; N] {
        &self.0
    }

    pub(crate) fn entries_mut(&mut self) -> &mut [Secret<E>; N] {
        &mut self.0
    }
}

impl Secret<E> {
    #[inline(always)]
    pub(crate) fn fused_lerp(self, other: Self, r: E) -> Self {
        Secret(self.0.fused_lerp(other.0, r))
    }

    #[inline(always)]
    pub(crate) fn weighted_gate_terms(weights: &[E], sample: impl Fn(usize) -> [Self; 3]) -> [Self; 3] {
        let mut sums = [[0u128; 2]; 3];
        let mut carries = [[0u64; 2]; 3];
        for (slot, weight) in weights.iter().enumerate() {
            let twice_im = (weight.im + weight.im).get();
            for (term, value) in sample(slot).into_iter().enumerate() {
                let mut add = |coordinate: usize, a: Fq, b: u64| {
                    let product = u128::from(a.get()) * u128::from(b);
                    let (sum, carry) = sums[term][coordinate].overflowing_add(product);
                    sums[term][coordinate] = sum;
                    carries[term][coordinate] += u64::from(carry);
                };
                add(0, value.0.re, weight.re.get());
                add(0, value.0.im, twice_im);
                add(1, value.0.re, weight.im.get());
                add(1, value.0.im, weight.re.get());
            }
        }
        core::array::from_fn(|i| Secret(E { re: reduce_wraps(sums[i][0], carries[i][0]), im: reduce_wraps(sums[i][1], carries[i][1]) }))
    }

    /// For u²=2 and w=a+bu, the two coordinates of w³−w use four base products.
    #[inline(always)]
    pub(crate) fn ternary_range(self) -> Self {
        let v = self.0;
        let a2 = v.re * v.re;
        let b2 = v.im * v.im;
        let twice_b2 = b2 + b2;
        let common = a2 + twice_b2 - Fq::ONE;
        Secret(E { re: v.re * (common + (twice_b2 + twice_b2)), im: v.im * (common + (a2 + a2)) })
    }

    /// Π_NC's range polynomial at `b = 4`, `NC(w) = w(w² − 1)(w² − 4)(w² − 9)`.
    #[inline(always)]
    pub(crate) fn septenary_range(self) -> Self {
        Secret(nc7(self.0))
    }

    /// `Fq2.ofBase` on a secret coefficient (the sum-check's coefficient and row tables).
    pub fn from_base(a: Secret<Fq>) -> Secret<E> {
        Secret(E::from_base(a.0))
    }
    #[inline(always)]
    pub(crate) fn lerp_base(lo: Secret<Fq>, hi: Secret<Fq>, r: E) -> Secret<E> {
        let d = hi.0 - lo.0;
        Secret(E { re: lo.0 + d * r.re, im: d * r.im })
    }
    /// `c x` with a public scalar, on both coordinates (`Fq2.ofBase c * x`, Lean's `ofBase_mul`).
    pub fn scale(&self, c: Fq) -> Secret<E> {
        Secret(self.0.scale(c))
    }
    #[cfg(feature = "compress")]
    #[inline(always)]
    pub(crate) fn square(self) -> Self {
        Secret(self.0.square())
    }
    #[cfg(feature = "compress")]
    pub(crate) fn re(self) -> Secret<Fq> {
        Secret(self.0.re)
    }
    #[cfg(feature = "compress")]
    pub(crate) fn im(self) -> Secret<Fq> {
        Secret(self.0.im)
    }
}

/// [`Secret::septenary_range`] on a value.
#[inline(always)]
pub(crate) fn nc7(v: E) -> E {
    let s = v * v;
    v * (((s - E::from_base(Fq::reduce(14))) * s + E::from_base(Fq::reduce(49))) * s - E::from_base(Fq::reduce(36)))
}

/// `NC` at `b = 4` on a small integer, `|v| ≤ 51` so `|NC(v)| < 2^41`.
#[inline(always)]
fn nc7_int(v: i64) -> i64 {
    let s = v * v;
    v * (s - 1) * (s - 4) * (s - 9)
}

/// `(7^i − 1)/2` for `i < 23`, the reach of `i` balanced base-7 digits.
pub(crate) const REACH7: [u64; 23] = {
    let mut reach = [0; 23];
    let mut i = 1;
    while i < reach.len() {
        reach[i] = 7 * reach[i - 1] + 3;
        i += 1;
    }
    reach
};

/// One round of balanced base-7 digits on `c`, `|c| ≤ (q − 1)/2 < 2^63 − 3`: the digit
/// `d ∈ [−3, 3]` with `c ≡ d (mod 7)`, and `c` becomes `(c − d)/7`. Branchless and division-free:
/// tests which of `c − d` is divisible by 7 by multiplying with `INV7 = 7⁻¹ mod 2^64` and checking
/// signed range `[−A, A]` (`A = (2^63 − 1)/7`), then divides exactly by the same multiplication
/// (proved in Lean `Proofs/IVC/Scheme/Septenary.lean`).
#[inline(always)]
pub(crate) fn septenary_step(c: &mut i64) -> i64 {
    const INV7: u64 = 0x6DB6_DB6D_B6DB_6DB7;
    const A: u64 = (i64::MAX / 7) as u64;
    let multiple_of_7 = |x: i64| -> i64 {
        let (_, outside) = (2 * A).overflowing_sub((x as u64).wrapping_mul(INV7).wrapping_add(A));
        !outside as i64
    };
    let digit = multiple_of_7(c.wrapping_sub(1))
        - multiple_of_7(c.wrapping_add(1))
        + 2 * (multiple_of_7(c.wrapping_sub(2)) - multiple_of_7(c.wrapping_add(2)))
        + 3 * (multiple_of_7(c.wrapping_sub(3)) - multiple_of_7(c.wrapping_add(3)));
    *c = (c.wrapping_sub(digit) as u64).wrapping_mul(INV7) as i64;
    digit
}

/// One round of DR-010's balanced ternary digits on `c`, `|c| < 2^63`: the digit `d ∈ {−1, 0, 1}`
/// with `c ≡ d (mod 3)`, and `c` becomes `(c − d)/3`. It tests which of `c`, `c − 1`, `c + 1` is a
/// multiple of 3 by multiplying with 3's inverse modulo 2^64, and divides exactly by the same
/// multiplication.
#[inline(always)]
fn ternary_step(c: &mut i64) -> i64 {
    const INV3: u64 = 0xAAAA_AAAA_AAAA_AAAB;
    // `x` with `|x| < 2^63` is a multiple of 3 iff `x · INV3`, as a signed word, is in `[−A, A]`.
    const A: u64 = (i64::MAX / 3) as u64;
    let multiple_of_3 = |x: i64| -> i64 {
        let (_, outside) = (2 * A).overflowing_sub((x as u64).wrapping_mul(INV3).wrapping_add(A));
        !outside as i64
    };
    let digit = multiple_of_3(c.wrapping_sub(1)) - multiple_of_3(c.wrapping_add(1));
    *c = (c.wrapping_sub(digit) as u64).wrapping_mul(INV3) as i64;
    digit
}

/// `ε = 2^64 mod q = 59`.
const EPS: u64 = Q.wrapping_neg();

/// `s mod q` for `|s| < 2^121`: `s ≡ (s mod 2^64) + 59 ⌊s / 2^64⌋` (Lean's `ofInt_split`), through
/// `Fq::reduce` and `Fq::from_i64`, both masked. The range kernels' one reduction a sum.
fn reduce_i128(s: i128) -> Fq {
    Fq::reduce(s as u64) + Fq::from_i64((s >> 64) as i64 * EPS as i64)
}

/// A public challenge as [`Secret::mul_challenge`] reads it, Lean's `negaRows`: its centred
/// coefficients `c_t`, in `[−2, 2]`, extended negacyclically. Entry `t` is `−c_t` below `D` and
/// `c_{t−D}` from `D` on, so entries `D − j` to `2D − 1 − j` are the coefficients of `X^j · c`.
pub(crate) struct ChallengeRows([i16; 2 * D]);

impl ChallengeRows {
    pub(crate) fn new(c: &Challenge) -> ChallengeRows {
        let c = c.ring().centred();
        ChallengeRows(core::array::from_fn(|t| if t < D { -(c[t] as i16) } else { c[t - D] as i16 }))
    }
}

/// A sum of ring elements times scalars, unreduced: each coefficient's word products as 128 bits
/// and a count of wraps, as a slot of [`Products`] holds them.
#[derive(Clone, Copy)]
pub(crate) struct Scaled {
    lo: [u128; D],
    hi: [u64; D],
}

impl Default for Scaled {
    fn default() -> Scaled {
        Scaled { lo: [0; D], hi: [0; D] }
    }
}

/// `sum + 2^128 · wraps mod q`, for a sum's 128 bits and at most `2^40` wraps:
/// `≡ (sum mod 2^64) + 59 ⌊sum / 2^64⌋ + 59² · wraps`, below `2^71`, reduced by [`reduce_i128`].
fn reduce_wraps(sum: u128, wraps: u64) -> Fq {
    reduce_i128(((sum >> 64) * EPS as u128 + (sum as u64) as u128 + (wraps * EPS * EPS) as u128) as i128)
}

#[cfg(all(feature = "prover", feature = "compress"))]
#[derive(Clone, Copy, Default)]
pub(crate) struct BaseProduct {
    lo: [u128; 2],
    carry: [u64; 2],
}
#[cfg(all(feature = "prover", feature = "compress"))]
impl BaseProduct {
    #[inline(always)]
    pub(crate) fn accumulate(&mut self, v: Secret<Fq>, h: E) {
        let x = u128::from(v.0.get());
        let (l0, c0) = self.lo[0].overflowing_add(x * u128::from(h.re.get()));
        self.lo[0] = l0;
        self.carry[0] += u64::from(c0);
        let (l1, c1) = self.lo[1].overflowing_add(x * u128::from(h.im.get()));
        self.lo[1] = l1;
        self.carry[1] += u64::from(c1);
    }
    pub(crate) fn value(self) -> Secret<E> {
        Secret(E { re: reduce_wraps(self.lo[0], self.carry[0]), im: reduce_wraps(self.lo[1], self.carry[1]) })
    }
}
#[cfg(all(feature = "prover", feature = "compress"))]
impl Secret<BaseProduct> {
    #[inline(always)]
    pub(crate) fn accumulate(&mut self, v: Secret<Fq>, h: E) {
        self.0.accumulate(v, h);
    }
    pub(crate) fn value(self) -> Secret<E> {
        self.0.value()
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct RangeProduct {
    lo: [u128; 2],
    carry: [u64; 2],
}
impl RangeProduct {
    #[cfg(all(feature = "prover", feature = "compress"))]
    #[inline(always)]
    pub(crate) fn weight(h: E) -> [u64; 3] {
        [h.re.get(), h.im.get(), (h.im + h.im).get()]
    }
    #[inline(always)]
    pub(crate) fn accumulate(&mut self, v: Secret<E>, weight: [u64; 3]) {
        let mut word = |i: usize, x: u64, y: u64| {
            let (lo, carry) = self.lo[i].overflowing_add(u128::from(x) * u128::from(y));
            self.lo[i] = lo;
            self.carry[i] += u64::from(carry);
        };
        word(0, v.0.re.get(), weight[0]);
        word(0, v.0.im.get(), weight[2]);
        word(1, v.0.re.get(), weight[1]);
        word(1, v.0.im.get(), weight[0]);
    }
    pub(crate) fn value(self) -> Secret<E> {
        Secret(E { re: reduce_wraps(self.lo[0], self.carry[0]), im: reduce_wraps(self.lo[1], self.carry[1]) })
    }
}
#[cfg(all(feature = "prover", feature = "compress"))]
impl Secret<RangeProduct> {
    #[inline(always)]
    pub(crate) fn accumulate(&mut self, v: Secret<E>, weight: [u64; 3]) {
        self.0.accumulate(v, weight);
    }
    pub(crate) fn value(self) -> Secret<E> {
        self.0.value()
    }
}

impl Secret<Rq> {
    pub(crate) fn early_range_terms(rings: &[Self], signed: &[[i8; D]], hi: &[E], first_bind: bool, threads: usize) -> SecretVec<E> {
        let (pairs, terms) = if first_bind { (D / 4, 4) } else { (D / 2, 1) };
        let count = pairs * 2 * terms;
        let work = |part: &mut SecretVec<E>, rows: core::ops::Range<usize>| {
            let mut sums = [[0i128; 2]; D * 2];
            for p in rows {
                let digits = signed.get(p).map_or_else(|| rings[p].0.centred(), |row| row.map(i64::from));
                let weight = [i128::from(hi[p].re.centre()), i128::from(hi[p].im.centre())];
                if first_bind {
                    for (d, sums) in digits.as_chunks::<4>().0.iter().zip(sums.as_chunks_mut::<8>().0.iter_mut()) {
                        for (x, out) in (2..=3).zip(sums.as_chunks_mut::<4>().0.iter_mut()) {
                            let u = d[0] + x * (d[2] - d[0]);
                            let v = d[1] + x * (d[3] - d[1]) - u;
                            for (sum, c) in out.iter_mut().zip([u * (u * u - 1), v * (3 * u * u - 1), 3 * u * v * v, v * v * v]) {
                                sum[0] += i128::from(c) * weight[0];
                                sum[1] += i128::from(c) * weight[1];
                            }
                        }
                    }
                } else {
                    for (d, sums) in digits.as_chunks::<2>().0.iter().zip(sums.as_chunks_mut::<2>().0.iter_mut()) {
                        for (x, sum) in (2..=3).zip(sums) {
                            let u = d[0] + x * (d[1] - d[0]);
                            let c = i128::from(u * (u * u - 1));
                            sum[0] += c * weight[0];
                            sum[1] += c * weight[1];
                        }
                    }
                }
            }
            for (v, sum) in part.iter_mut().zip(sums) {
                *v = *v + Secret(E { re: reduce_i128(sum[0]), im: reduce_i128(sum[1]) });
            }
        };
        super::split(threads, rings.len().max(signed.len()), || SecretVec::zeros(count), work, crate::folding::claims::merged::prover::add)
    }
}

pub(crate) struct WordDot<const N: usize> {
    pub(crate) limbs: [[[i32; N]; 2]; 2],
}
impl<const N: usize> WordDot<N> {
    pub(crate) fn new(weights: impl Fn(usize) -> [i64; 2]) -> Self {
        Self {
            limbs: core::array::from_fn(|a| {
                [core::array::from_fn(|i| (weights(i)[a] as i32) ^ i32::MIN), core::array::from_fn(|i| (weights(i)[a] >> 32) as i32)]
            }),
        }
    }
    #[inline(always)]
    pub(crate) fn dot(&self, c: &[i16; N]) -> [i128; 2] {
        let bias = i128::from(c.iter().map(|&x| i32::from(x)).sum::<i32>()) << 31;
        self.limbs.each_ref().map(|axis| {
            let [lo, hi] = axis.each_ref().map(|w| c.iter().zip(w).map(|(&a, &b)| i64::from(a) * i64::from(b)).sum::<i64>());
            (i128::from(hi) << 32) + i128::from(lo) + bias
        })
    }
}
#[inline(always)]
pub(crate) fn one_bound(digits: &[i8; 64], x: i16) -> [i16; 64] {
    let mut out = [0i16; 64];
    for (d, terms) in digits.as_chunks::<4>().0.iter().zip(out.as_chunks_mut::<4>().0) {
        let [a, b, c, d] = d.map(i16::from);
        let u = a + x * (c - a);
        let v = b + x * (d - b) - u;
        let u2 = u * u;
        let v2 = v * v;
        *terms = [u * (u2 - 1), v * (3 * u2 - 1), 3 * u * v2, v * v2];
    }
    out
}

#[inline(always)]
pub(crate) fn zero_bound(digits: &[i8; 64], x: i16) -> [i16; 32] {
    core::array::from_fn(|j| {
        let a = i16::from(digits[2 * j]);
        let b = i16::from(digits[2 * j + 1]);
        let u = a + x * (b - a);
        u * (u * u - 1)
    })
}

pub(crate) enum DigitLines {
    First(Vec<WordDot<32>>),
    Second(Vec<WordDot<64>>),
}
impl DigitLines {
    pub(crate) fn prepare(lines: &crate::folding::claims::merged::prover::Lines) -> Option<Self> {
        use crate::folding::claims::merged::prover::Lines;
        fn centre(lo: u32, hi: u32) -> i64 {
            Fq::reduce(u64::from(lo) | (u64::from(hi) << 32)).centre()
        }
        match lines {
            Lines::Digits(v) if v.len() <= 5 => Some(Self::First(v.iter().map(|w| WordDot::new(|i| w[i])).collect())),
            Lines::DigitsTernary(lines) => {
                let points = (0..4)
                    .map(|x| {
                        WordDot::new(|i| {
                            if x < 2 {
                                return [0; 2];
                            }
                            let k = x - 2;
                            [centre(lines.re_lo[k][i], lines.re_hi[k][i]), centre(lines.im_lo[k][i], lines.im_hi[k][i])]
                        })
                    })
                    .collect();
                Some(Self::First(points))
            }
            Lines::OneBound { re_lo, re_hi, im_lo, im_hi, .. } => {
                let points = (0..re_lo.len())
                    .map(|x| {
                        WordDot::new(|i| {
                            let (k, y) = (i % 4, i / 4);
                            [centre(re_lo[x][k][y], re_hi[x][k][y]), centre(im_lo[x][k][y], im_hi[x][k][y])]
                        })
                    })
                    .collect();
                Some(Self::Second(points))
            }
            _ => None,
        }
    }
    #[inline(always)]
    pub(crate) fn evaluate(&self, digits: &[i8; D], out: &mut [Secret<E>]) {
        let make = |[re, im]: [i128; 2]| Secret(E { re: reduce_i128(re), im: reduce_i128(im) });
        match self {
            Self::First(points) => {
                for (x, (dst, weights)) in out.iter_mut().zip(points).enumerate() {
                    *dst = if x < 2 { Secret::new(E::ZERO) } else { make(weights.dot(&zero_bound(digits, x as i16))) };
                }
            }
            Self::Second(points) => {
                for (x, (dst, weights)) in out.iter_mut().zip(points).enumerate() {
                    *dst = make(weights.dot(&one_bound(digits, x as i16)));
                }
            }
        }
    }
}

impl Secret<Scaled> {
    /// `self += c · x` with a public scalar `c`, unreduced: 64 word products, each added with its
    /// carry counted. Below `2^40` additions a sum keeps [`reduce_wraps`]' bound.
    pub(crate) fn add(&mut self, c: Fq, x: &Secret<Rq>) {
        let c = c.get() as u128;
        for ((lo, hi), xt) in self.0.lo.iter_mut().zip(&mut self.0.hi).zip(x.0.coeffs()) {
            let (s, wrapped) = lo.overflowing_add(c * xt.get() as u128);
            *lo = s;
            *hi += wrapped as u64;
        }
    }
    /// The sum, reduced.
    pub(crate) fn value(&self) -> Secret<Rq> {
        Secret(Rq::from_coeffs(core::array::from_fn(|t| reduce_wraps(self.0.lo[t], self.0.hi[t]))))
    }
}

/// Accumulates public scalar multiples of a witness element. Each element is prepared once,
/// then reused across its witness and matrix claims.
pub(crate) trait ClaimScale: Copy + Default + Send {
    type Operand;
    fn prepare(x: &Secret<Rq>) -> Self::Operand;
    fn accumulate(sum: &mut Secret<Self>, c: Fq, x: &Self::Operand);
    fn finish(sum: &Secret<Self>) -> Secret<Rq>;
}

impl ClaimScale for Scaled {
    type Operand = Secret<Rq>;
    fn prepare(x: &Secret<Rq>) -> Self::Operand { *x }
    fn accumulate(sum: &mut Secret<Self>, c: Fq, x: &Self::Operand) { sum.add(c, x); }
    fn finish(sum: &Secret<Self>) -> Secret<Rq> { sum.value() }
}

/// For fresh encoded digits d in −1..=1, accumulate (d+1) times the two 32-bit
/// halves of each scalar. Subtract the common sum of the scalars at reduction. Each
/// layout has at most 2^24 elements and at most D pieces per element, so each limb
/// is below 2^30 · 2 · 2^32 and the signed reconstruction is below 2^94 in magnitude.
#[derive(Clone, Copy)]
pub(crate) struct TernaryScaled {
    low: [u64; D],
    high: [u64; D],
    bias: u128,
}

impl Default for TernaryScaled {
    fn default() -> Self { Self { low: [0; D], high: [0; D], bias: 0 } }
}

impl ClaimScale for TernaryScaled {
    type Operand = Secret<[u32; D]>;
    fn prepare(x: &Secret<Rq>) -> Self::Operand {
        Secret(core::array::from_fn(|t| {
            // The canonical encodings of −1, 0, 1 are q−1 (high bit set), 0 and 1.
            let word = x.0.coeff(t).get() as i64;
            (((word >> 63) | (word & 1)) + 1) as u32
        }))
    }
    fn accumulate(sum: &mut Secret<Self>, c: Fq, x: &Self::Operand) {
        let low = c.get() as u32;
        let high = (c.get() >> 32) as u32;
        for (t, &digit) in x.0.iter().enumerate() {
            sum.0.low[t] += u64::from(digit) * u64::from(low);
            sum.0.high[t] += u64::from(digit) * u64::from(high);
        }
        sum.0.bias += u128::from(c.get());
    }
    fn finish(sum: &Secret<Self>) -> Secret<Rq> {
        Secret(Rq::from_coeffs(core::array::from_fn(|t| {
            reduce_i128(i128::from(sum.0.low[t]) + (i128::from(sum.0.high[t]) << 32) - sum.0.bias as i128)
        })))
    }
}

/// [`TernaryScaled`] for balanced base-7 digits `d ∈ [−3, 3]`: accumulate `d + 3` times the two
/// 32-bit halves of each scalar, and subtract three times the scalars' sum at reduction.
#[derive(Clone, Copy)]
pub(crate) struct SeptenaryScaled {
    low: [u64; D],
    high: [u64; D],
    bias: u128,
}

impl SeptenaryScaled {
    /// The most elements whose claims this accumulator sums without a limb wrapping:
    /// each element contributes at most `6 * (2^32 - 1)` to `low[t]` and `high[t]`, and
    /// `2^23 * 6 * (2^32 - 1) = 3 * 2^56 - 3 * 2^24 < 2^64` (headroom `> 6` bits; `bias`
    /// accumulates `2^23 * q < 2^87 < 2^128`).
    pub(crate) const FITS: usize = 1 << 23;
}

impl Default for SeptenaryScaled {
    fn default() -> Self {
        Self { low: [0; D], high: [0; D], bias: 0 }
    }
}

impl ClaimScale for SeptenaryScaled {
    type Operand = Secret<[u32; D]>;
    fn prepare(x: &Secret<Rq>) -> Self::Operand {
        Secret(core::array::from_fn(|t| (x.0.coeff(t).centre() + 3) as u32))
    }
    fn accumulate(sum: &mut Secret<Self>, c: Fq, x: &Self::Operand) {
        let low = c.get() as u32;
        let high = (c.get() >> 32) as u32;
        for (t, &digit) in x.0.iter().enumerate() {
            sum.0.low[t] += u64::from(digit) * u64::from(low);
            sum.0.high[t] += u64::from(digit) * u64::from(high);
        }
        sum.0.bias += u128::from(c.get());
    }
    fn finish(sum: &Secret<Self>) -> Secret<Rq> {
        Secret(Rq::from_coeffs(core::array::from_fn(|t| {
            reduce_i128(i128::from(sum.0.low[t]) + (i128::from(sum.0.high[t]) << 32) - 3 * sum.0.bias as i128)
        })))
    }
}

#[cfg(feature = "compress")]
impl Secret<pgl_arith::rq::evaluations::EvaluationProducts> {
    pub(crate) fn add_public_product(
        &mut self,
        public: &pgl_arith::rq::evaluations::Evaluations,
        secret: &Secret<pgl_arith::rq::evaluations::Evaluations>,
    ) {
        self.0.add(public, &secret.0);
    }
    pub(crate) fn add_evaluations<const N: usize>(
        &mut self, mask: &mut Self, public: [&pgl_arith::rq::evaluations::Evaluations; N],
        masked_words: &[Secret<pgl_arith::rq::evaluations::Evaluations>; N], mask_words: &[Secret<pgl_arith::rq::evaluations::Evaluations>; N],
    ) {
        self.0.add_pair(&mut mask.0, public, masked_words.each_ref().map(|word| &word.0), mask_words.each_ref().map(|word| &word.0));
    }

    pub(crate) fn add_batch<const C: usize, const W: usize>(
        rows: [(&mut Self, &mut Self); W],
        public: [&pgl_arith::rq::evaluations::Evaluations; C],
        operands: &[super::cpu::MaskedColumns<C>; W],
    ) {
        pgl_arith::rq::evaluations::EvaluationProducts::add_batch(
            rows.map(|(m, r)| (&mut m.0, &mut r.0)), public,
            operands.each_ref().map(|(w,r)| (w.each_ref().map(|v| &v.0), r.each_ref().map(|v| &v.0))),
        );
    }

    pub(crate) fn merge_evaluations(&mut self, rhs: &Self) {
        self.0.merge(&rhs.0);
    }

    pub(crate) fn evaluation_value(&self) -> Secret<Rq> {
        Secret(self.0.value())
    }
}

impl Secret<Toom8Products> {
    pub(crate) fn add_toom8_contiguous<const N: usize>(
        &mut self,
        mask: &mut Self,
        public: &[Toom8Pieces; N],
        masked_words: &Secret<[Toom8Pieces; N]>,
        mask_words: &Secret<[Toom8Pieces; N]>,
    ) {
        self.0.add_pair_contiguous(&mut mask.0, public, &masked_words.0, &mask_words.0);
    }

    pub(crate) fn merge_toom8(&mut self, rhs: &Self) {
        self.0.merge(&rhs.0);
    }

    pub(crate) fn toom8_value(&self) -> Secret<Rq> {
        Secret(self.0.value())
    }
}

impl<const N: usize> Secret<[Toom8Pieces; N]> {
    pub(crate) fn zero_toom8_array() -> Self {
        Secret([Toom8Pieces::ZERO; N])
    }

    pub(crate) fn write_toom8(&mut self, index: usize, value: &Secret<Rq>) {
        self.0[index].prepare(&value.0);
    }
}

impl Secret<Products> {
    /// `self += a · b` with a public `a`, unreduced (`Products::add`).
    pub fn add(&mut self, a: &Pieces, b: &Secret<Pieces>) {
        self.0.add(a, &b.0);
    }
    /// The sum, reduced (`Products::value`).
    pub fn value(&self) -> Secret<Rq> {
        Secret(self.0.value())
    }
}

/// The fixed-geometry kernel the CPU uses for short masked commitments. Keeps the
/// masked witness and the mask inside the secret boundary during preparation and reduction.
pub(super) trait MaskedProducts: Copy + Default {
    type Pieces: Copy;
    const ZERO_PIECES: Self::Pieces;

    fn prepare(key: &Rq, out: &mut Self::Pieces);
    fn prepare_secret(r: &Secret<Rq>, out: &mut Secret<Self::Pieces>) {
        Self::prepare(&r.0, &mut out.0);
    }
    fn accumulate(out: &mut Secret<Self>, key: &Self::Pieces, operand: &Secret<Self::Pieces>);
    fn reduced(sum: &Secret<Self>) -> Secret<Rq>;
}

impl MaskedProducts for Products {
    type Pieces = Pieces;
    const ZERO_PIECES: Pieces = Pieces::ZERO;

    fn prepare(key: &Rq, out: &mut Pieces) {
        key.pieces(out);
    }
    fn accumulate(out: &mut Secret<Self>, key: &Pieces, operand: &Secret<Pieces>) {
        out.add(key, operand);
    }
    fn reduced(sum: &Secret<Self>) -> Secret<Rq> {
        sum.value()
    }
}

impl Secret<Rq> {
    #[cfg(feature = "compress")]
    pub(crate) fn evaluations(&self, out: &mut Secret<pgl_arith::rq::evaluations::Evaluations>) {
        self.0.evaluations(&mut out.0);
    }

    /// The element as the commitment multiplies it, written into `out` (`Rq::pieces`).
    pub fn pieces(&self, out: &mut Secret<Pieces>) {
        self.0.pieces(&mut out.0);
    }

    /// Write successive secret digits into the specified public lane range.
    pub(crate) fn write_lane_digits(&mut self, start: usize, digits: &[Secret<Fq>]) {
        for (dst, digit) in self.0.coeffs_mut()[start..][..digits.len()].iter_mut().zip(digits) {
            *dst = digit.0;
        }
    }

    /// From secret coefficients.
    pub fn from_coeffs(c: [Secret<Fq>; D]) -> Secret<Rq> {
        Secret(Rq::from_coeffs(c.map(|x| x.0)))
    }
    pub(crate) fn add_scaled_coefficient(&mut self, slot: usize, witness: Secret<Fq>, scale: Fq) {
        let value = &mut self.0.coeffs_mut()[slot];
        if scale == Fq::ONE {
            *value += witness.0;
        } else if scale == -Fq::ONE {
            *value -= witness.0;
        } else {
            *value += witness.0 * scale;
        }
    }

    /// Coefficient `i` (a structural index).
    pub fn coeff(&self, i: usize) -> Secret<Fq> {
        Secret(self.0.coeff(i))
    }
    /// Bind one of the six coefficient bits in matrix-row scratch storage. The first bind
    /// replaces each pair of base coefficients with the two coordinates of its extension
    /// value. Later binds replace each pair of extension values with one, in the same buffer.
    pub(crate) fn bind_matrix_entries(&mut self, remaining: usize, r: E) {
        let words = self.0.coeffs_mut();
        if remaining == D / 2 {
            for pair in words.as_chunks_mut::<2>().0 {
                let value = E::from_base(pair[0]) + r.scale(pair[1] - pair[0]);
                *pair = [value.re, value.im];
            }
        } else {
            for i in 0..remaining {
                let j = 4 * i;
                let a = E { re: words[j], im: words[j + 1] };
                let b = E { re: words[j + 2], im: words[j + 3] };
                let value = a + r * (b - a);
                words[2 * i] = value.re;
                words[2 * i + 1] = value.im;
            }
        }
    }

    pub(crate) fn bound_matrix_entry(&self, i: usize) -> Secret<E> {
        Secret(E { re: self.0.coeff(2 * i), im: self.0.coeff(2 * i + 1) })
    }

    /// `scale c x` with a public scalar.
    pub fn scale(&self, c: Fq) -> Secret<Rq> {
        Secret(self.0.scale(c))
    }

    /// `c · self` for a public challenge `c` and a digit element `self`, in small integers (Lean's
    /// `coeff_mul_negaConv`, `negaConv_eq_rows` and `mul_rows_v1`): coefficient `k` is the residue
    /// of `Σ_j d_j · r_{k+D−j}`, with the digits `d = centre(self)` and `r` the challenge's rows.
    ///
    /// `self` is an element of `w₁ = encodeLaneC z`, so every coefficient is a digit in
    /// `{−1, 0, 1}`, and every `|c_t| ≤ 2`, so each partial sum is at most `64 · 2 = 128` in size
    /// and the `i16` sums do not wrap.
    /// Branchless: `centre`, then multiplications and additions at public indices, in loops over
    /// public counts.
    pub(crate) fn mul_challenge(&self, c: &ChallengeRows) -> Secret<Rq> {
        let d = self.0.centred();
        let mut sum = [0i16; D];
        for (j, &dj) in d.iter().enumerate() {
            let row: &[i16; D] = c.0[D - j..2 * D - j].try_into().expect("a row is D entries");
            for (s, &r) in sum.iter_mut().zip(row) {
                *s += dj as i16 * r;
            }
        }
        Secret(Rq::from_coeffs(sum.map(|s| Fq::from_i64(s.into()))))
    }

    #[inline(always)]
    pub(crate) fn from_signed(digits: &[i8; D]) -> Self {
        Secret(Rq::from_coeffs(digits.map(|x| Fq::from_i64(i64::from(x)))))
    }
    /// Round 0's range term of the merged sum-check on a digit element (Lean's
    /// `coord_roundZero`): at each point `x`, `out[x] = Σ_y NC(d_{2y} + x(d_{2y+1} − d_{2y})) · e_{x,y}`
    /// with `NC(v) = ∏_{|a| < b} (v − a)`, the digits `d = centre(self)` and `eq[x][y]` the centred
    /// coordinates of `e_{x,y}`, the public `eq(·, α_lo)` line of slot pair `y` at `x`. The sums
    /// are in integers and reduce once a coordinate, `s ≡ (s mod 2^64) + 59 ⌊s / 2^64⌋`
    /// (`ofInt_split`).
    ///
    /// `self` is an element of `w₁ = encodeLaneC z`, so every coefficient is a digit in
    /// `{−1, 0, 1}`. With `b ≤ 2` and `x ≤ 2b`, `|v| ≤ 7`, `|NC(v)| ≤ 336` and each sum is below
    /// `32 · 336 · 2^63 < 2^77`, so no step wraps. Branchless: `centre`, multiplications and
    /// additions, at public indices.
    pub(crate) fn range_round0(&self, b: usize, eq: &[[[i64; 2]; D / 2]], out: &mut [Secret<E>]) {
        Self::range_signed_zero(&self.0.centred(), b, eq, out)
    }
    #[inline(always)]
    pub(crate) fn range_signed_zero(d: &[i64; D], b: usize, eq: &[[[i64; 2]; D / 2]], out: &mut [Secret<E>]) {
        if b == 2 {
            for (x, (o, line)) in out.iter_mut().zip(eq).enumerate() {
                // The encoder emits ternary digits even when a source column overflows its span.
                // At 0 and 1 the line hits those digits; its range polynomial therefore vanishes.
                let mut sum = [0i128; 2];
                if x >= 2 {
                    for (pair, weight) in d.as_chunks::<2>().0.iter().zip(line) {
                        let v = pair[0] + x as i64 * (pair[1] - pair[0]);
                        let nc = i128::from(v * (v * v - 1));
                        sum[0] += nc * i128::from(weight[0]);
                        sum[1] += nc * i128::from(weight[1]);
                    }
                }
                *o = Secret(E { re: reduce_i128(sum[0]), im: reduce_i128(sum[1]) });
            }
            return;
        }
        let b = b as i64;
        for (x, (o, line)) in out.iter_mut().zip(eq).enumerate() {
            let mut sum = [0i128; 2];
            for (y, e) in line.iter().enumerate() {
                let v = d[2 * y] + x as i64 * (d[2 * y + 1] - d[2 * y]);
                let nc = if b == 4 { nc7_int(v) } else { (1 - b..b).fold(1, |p, a| p * (v - a)) } as i128;
                sum[0] += nc * e[0] as i128;
                sum[1] += nc * e[1] as i128;
            }
            *o = Secret(E { re: reduce_i128(sum[0]), im: reduce_i128(sum[1]) });
        }
    }

    /// Round 0's range sum for ternary coefficients at the four points 0 through 3.
    pub(crate) fn range_round0_ternary(
        &self,
        re_lo: &[[u32; D / 2]; 2],
        re_hi: &[[u32; D / 2]; 2],
        im_lo: &[[u32; D / 2]; 2],
        im_hi: &[[u32; D / 2]; 2],
        bias: &[E; 2],
        out: &mut [Secret<E>],
    ) {
        let d: [i32; D] = core::array::from_fn(|t| {
            let w = self.0.coeff(t).get() as i64;
            ((w >> 63) | (w & 1)) as i32
        });
        let mut u2 = [0u32; D / 2];
        let mut u3 = [0u32; D / 2];
        for y in 0..D / 2 {
            let d0 = d[2 * y];
            let dd = d[2 * y + 1] - d0;
            let v2 = d0 + 2 * dd;
            let v3 = d0 + 3 * dd;
            u2[y] = (v2 * (v2 * v2 - 1) + 24) as u32;
            u3[y] = (v3 * (v3 * v3 - 1) + 120) as u32;
        }
        out[0] = Secret(E::ZERO);
        out[1] = Secret(E::ZERO);
        for (idx, coeffs) in [(0usize, &u2), (1usize, &u3)] {
            let (mut rl, mut rh, mut il, mut ih) = (0u64, 0u64, 0u64, 0u64);
            let (wrl, wrh, wil, wih) = (&re_lo[idx], &re_hi[idx], &im_lo[idx], &im_hi[idx]);
            for y in 0..D / 2 {
                let c = u64::from(coeffs[y]);
                rl += c * u64::from(wrl[y]);
                rh += c * u64::from(wrh[y]);
                il += c * u64::from(wil[y]);
                ih += c * u64::from(wih[y]);
            }
            let re = reduce_wraps(u128::from(rl) + (u128::from(rh) << 32), 0) - bias[idx].re;
            let im = reduce_wraps(u128::from(il) + (u128::from(ih) << 32), 0) - bias[idx].im;
            out[2 + idx] = Secret(E { re, im });
        }
    }

    /// With one bound bit r and b=2, the line through four digits is u+v·r,
    /// with u the line through digits 0 and 2, and u+v the line through 1 and 3.
    /// NC(u+vr) has four small integer coefficients in powers of r (|c_k| ≤ 8748 for x ≤ 4).
    /// Adding bias 16384 keeps every limb product sum below 2^53.
    pub(crate) fn range_one_bound(
        &self,
        re_lo: &[[[u32; D / 4]; 4]],
        re_hi: &[[[u32; D / 4]; 4]],
        im_lo: &[[[u32; D / 4]; 4]],
        im_hi: &[[[u32; D / 4]; 4]],
        bias: &[E],
        out: &mut [Secret<E>],
    ) {
        const BIAS: i32 = 16_384;
        let d: [i32; D] = core::array::from_fn(|t| {
            let w = self.0.coeff(t).get() as i64;
            ((w >> 63) | (w & 1)) as i32
        });
        for x in 0..out.len() {
            let xi = x as i32;
            let mut c = [[0u32; D / 4]; 4];
            if x < 2 {
                for y in 0..D / 4 {
                    let u = if x == 0 { d[4 * y] } else { d[4 * y + 2] };
                    let v = (if x == 0 { d[4 * y + 1] } else { d[4 * y + 3] }) - u;
                    let u2 = u * u;
                    let v2 = v * v;
                    c[1][y] = (v * (3 * u2 - 1) + BIAS) as u32;
                    c[2][y] = (3 * u * v2 + BIAS) as u32;
                    c[3][y] = (v * v2 + BIAS) as u32;
                }
            } else {
                for y in 0..D / 4 {
                    let d0 = d[4 * y];
                    let d1 = d[4 * y + 1];
                    let u = d0 + xi * (d[4 * y + 2] - d0);
                    let v = d1 + xi * (d[4 * y + 3] - d1) - u;
                    let u2 = u * u;
                    let v2 = v * v;
                    c[0][y] = (u * (u2 - 1) + BIAS) as u32;
                    c[1][y] = (v * (3 * u2 - 1) + BIAS) as u32;
                    c[2][y] = (3 * u * v2 + BIAS) as u32;
                    c[3][y] = (v * v2 + BIAS) as u32;
                }
            }
            let (mut rl, mut rh, mut il, mut ih) = (0u64, 0u64, 0u64, 0u64);
            let start_k = if x < 2 { 1 } else { 0 };
            for k in start_k..4 {
                let ck = &c[k];
                let (wrl, wrh, wil, wih) = (&re_lo[x][k], &re_hi[x][k], &im_lo[x][k], &im_hi[x][k]);
                for y in 0..D / 4 {
                    let v = u64::from(ck[y]);
                    rl += v * u64::from(wrl[y]);
                    rh += v * u64::from(wrh[y]);
                    il += v * u64::from(wil[y]);
                    ih += v * u64::from(wih[y]);
                }
            }
            let re = reduce_wraps(u128::from(rl) + (u128::from(rh) << 32), 0) - bias[x].re;
            let im = reduce_wraps(u128::from(il) + (u128::from(ih) << 32), 0) - bias[x].im;
            out[x] = Secret(E { re, im });
        }
    }

    /// The range term of a coefficient round with `j ≥ 1` bits bound at `ρ` (Lean's
    /// `coord_entry_int`, `nc_square`, `coord_sum_mul_words` and `lazy_residue`): slot pair `y`'s
    /// entries are `A_y = Σ_k eq(ρ, k) · d_{2y·2^j + k}` and `B_y`, the same at `2y + 1`, on the
    /// digits `d = centre(self)`, and at each point `x`,
    /// `out[x] = Σ_y NC(A_y + x(B_y − A_y)) · e_{x,y}` with `e_{x,y}` the public `eq(·, α_lo)` line of
    /// slot pair `y` at `x`. `lo[k]` holds `eq(ρ, k)`'s centred coordinates, and `eq[x][y]` the
    /// line's words and its doubled `im`, `[re, im, 2 im mod q]`.
    ///
    /// `self` is an element of `w₁ = encodeLaneC z`, so every coefficient is a digit in
    /// `{−1, 0, 1}`. An entry's coordinate is one signed product of 64 by 64 bits a digit, summed
    /// in `i128` over `2^j ≤ 32` digits, below `2^68`, and reduced once. `NC(v) = v · ∏_{k=1}^{b−1} (v · v − k²)` in E. Each coordinate of
    /// `NC · e` is two word products, summed over the pairs exactly in 128 bits and a count of
    /// wraps, at most 32 products and 32 wraps, and each sum reduces once by `2^64 ≡ 59` and
    /// `2^128 ≡ 59²`. Branchless: multiplications and additions with carry, at public indices,
    /// loops over public counts. A digit selecting words by masks would be the same sum, but LLVM
    /// turns those selects into branches on the digit's sign (read in the release assembly).
    pub(crate) fn range_bound(&self, b: usize, lo: &[[i64; 2]], eq: &[[[u64; 3]; D / 4]], out: &mut [Secret<E>]) {
        let d = self.0.centred();
        let entry = |t: usize| {
            let mut sum = [0i128; 2];
            for (k, w) in lo.iter().enumerate() {
                let c = d[t * lo.len() + k] as i128;
                sum[0] += c * w[0] as i128;
                sum[1] += c * w[1] as i128;
            }
            E { re: reduce_i128(sum[0]), im: reduce_i128(sum[1]) }
        };
        let pairs = D / (2 * lo.len());
        let mut at = [E::ZERO; D / 4];
        let mut slope = [E::ZERO; D / 4];
        for y in 0..pairs {
            at[y] = entry(2 * y);
            slope[y] = entry(2 * y + 1) - at[y];
        }
        for (o, line) in out.iter_mut().zip(eq) {
            // Each coordinate's `Σ_y` of word products, as `sum + 2^128 · wraps`.
            let mut sum = [0u128; 2];
            let mut wraps = [0u64; 2];
            let mut mac = |i: usize, a: Fq, w: u64| {
                let (s, wrapped) = sum[i].overflowing_add(a.get() as u128 * w as u128);
                sum[i] = s;
                wraps[i] += wrapped as u64;
            };
            for y in 0..pairs {
                let v = at[y];
                let nc = if b == 4 { nc7(v) } else { (1..b as u64).fold(v, |p, k| p * (v * v - E::from_base(Fq::reduce(k * k)))) };
                let [re, im, im2] = line[y];
                mac(0, nc.re, re);
                mac(0, nc.im, im2);
                mac(1, nc.re, im);
                mac(1, nc.im, re);
                at[y] = v + slope[y];
            }
            *o = Secret(E { re: reduce_wraps(sum[0], wraps[0]), im: reduce_wraps(sum[1], wraps[1]) });
        }
    }

    /// Bind the first two bits of each group of four ternary digits. Each signed coordinate sum
    /// has magnitude at most four times 2^63, within the signed reduction's bound.
    pub(crate) fn bind_four_digits(&self, weights: &[[i64; 2]; 4]) -> [Secret<E>; D / 4] {
        Self::bind_signed_four(&self.0.centred(), weights)
    }
    #[inline(always)]
    pub(crate) fn bind_signed_four(digits: &[i64; D], weights: &[[i64; 2]; 4]) -> [Secret<E>; D / 4] {
        core::array::from_fn(|i| {
            let mut sum = [0i128; 2];
            for (&digit, weight) in digits[4 * i..4 * i + 4].iter().zip(weights) {
                sum[0] += i128::from(digit) * i128::from(weight[0]);
                sum[1] += i128::from(digit) * i128::from(weight[1]);
            }
            Secret(E { re: reduce_i128(sum[0]), im: reduce_i128(sum[1]) })
        })
    }

    pub(crate) fn bound_digit_entries(entries: &[Secret<E>], b: usize, lines: &[[[u64; 3]; D / 4]], out: &mut [Secret<E>]) {
        let entry = |i: usize| entries[i].0;
        // There are at most 32 bound entries after the first coefficient round.
        match (entries.len(), b) {
            (32, 2) => Self::eval_bound_lines::<16, true>(entry, b, lines, out),
            (16, 2) => Self::eval_bound_lines::<8, true>(entry, b, lines, out),
            (8, 2) => Self::eval_bound_lines::<4, true>(entry, b, lines, out),
            (4, 2) => Self::eval_bound_lines::<2, true>(entry, b, lines, out),
            (2, 2) => Self::eval_bound_lines::<1, true>(entry, b, lines, out),
            _ => unreachable!("the bound cubic rounds have two to 32 entries"),
        }
    }

    #[inline(always)]
    fn eval_bound_lines<const P: usize, const CUBIC: bool>(entry: impl Fn(usize) -> E, b: usize, eq: &[[[u64; 3]; D / 4]], out: &mut [Secret<E>]) {
        let mut at = [E::ZERO; P];
        let mut slope = [E::ZERO; P];
        for y in 0..P {
            at[y] = entry(2 * y);
            slope[y] = entry(2 * y + 1) - at[y];
        }
        for (o, line) in out.iter_mut().zip(eq) {
            // Each coordinate's `Σ_y` of word products, as `sum + 2^128 · wraps`.
            let mut sum = [0u128; 2];
            let mut wraps = [0u64; 2];
            let mut mac = |i: usize, a: Fq, w: u64| {
                let (s, wrapped) = sum[i].overflowing_add(a.get() as u128 * w as u128);
                sum[i] = s;
                wraps[i] += wrapped as u64;
            };
            for y in 0..P {
                let v = at[y];
                let nc = if CUBIC {
                    Secret(v).ternary_range().0
                } else {
                    (1..b as u64).fold(v, |p, k| p * (v * v - E::from_base(Fq::reduce(k * k))))
                };
                let [re, im, im2] = line[y];
                mac(0, nc.re, re);
                mac(0, nc.im, im2);
                mac(1, nc.re, im);
                mac(1, nc.im, re);
                at[y] = v + slope[y];
            }
            *o = Secret(E { re: reduce_wraps(sum[0], wraps[0]), im: reduce_wraps(sum[1], wraps[1]) });
        }
    }

    /// `Σ_b k_b · cf(self)_{first+b}` for a public `k ∈ E^n`, `first + n ≤ 64`, a product in E a
    /// coefficient: a slot block's entry (`folding::claims::merged::prover::entry`), and on all 64 coefficients a
    /// reading `ct(c · self)` from its multipliers (Lean's `ctAtC_mul_eq_sum`). Each coordinate's
    /// `n` word products are summed exactly in 128 bits and a count of wraps, at most 64, and
    /// reduced once ([`reduce_wraps`]). Branchless: multiplications and additions with carry, at
    /// public indices.
    pub(crate) fn dot(&self, first: usize, k: &[E]) -> Secret<E> {
        let (mut sum, mut wraps) = ([0u128; 2], [0u64; 2]);
        for (xt, kt) in self.0.coeffs()[first..first + k.len()].iter().zip(k) {
            for (i, c) in [kt.re, kt.im].into_iter().enumerate() {
                let (s, wrapped) = sum[i].overflowing_add(xt.get() as u128 * c.get() as u128);
                sum[i] = s;
                wraps[i] += wrapped as u64;
            }
        }
        Secret(E { re: reduce_wraps(sum[0], wraps[0]), im: reduce_wraps(sum[1], wraps[1]) })
    }

    /// `infNorm(self) ≤ bound` without producing the norm: every coefficient's `|centre|` compared
    /// by `subtle`, the results AND-ed, no early exit.
    pub fn inf_norm_le(&self, bound: u64) -> Secret<Choice> {
        let over = self.0.coeffs().iter().fold(Choice::from(0), |acc, c| acc | c.abs_centre().ct_gt(&bound));
        Secret(!over)
    }
    /// Constant-time equality with a public ring element.
    pub fn ct_eq(&self, public: &Rq) -> Secret<Choice> {
        Secret(ct_eq_rq(&self.0, public))
    }
}

impl BitAnd for Secret<Choice> {
    type Output = Secret<Choice>;
    /// Non-short-circuit: both sides are always computed.
    fn bitand(self, rhs: Secret<Choice>) -> Secret<Choice> {
        Secret(self.0 & rhs.0)
    }
}

impl Secret<Choice> {
    /// The verdict, the one bit the final check reveals.
    pub(crate) fn verdict(self) -> bool {
        bool::from(self.declassify(Reason::Verdict))
    }
}

fn ct_eq_rq(a: &Rq, b: &Rq) -> Choice {
    a.coeffs().iter().zip(b.coeffs()).fold(Choice::from(1), |acc, (x, y)| acc & x.get().ct_eq(&y.get()))
}

// --- Owned buffers of secrets --------------------------------------------------------------------

/// An owned buffer of secrets, wiped on drop. Kernels read it as `&[Secret<T>]`.
///
/// Rule: allocate a secret buffer at its final size (`zeros`, or `collect` from an exact-size
/// iterator, which `FromIterator` reserves for). A buffer that grows by reallocation leaves its old
/// allocation behind unwiped.
#[derive(Clone, Default)]
pub struct SecretVec<T: Copy + Default>(Vec<Secret<T>>);

/// The prover's assignment `z ∈ F_q^M` (column 0 is the constant 1 and is not read). Secret on
/// entry: [`SecretVec::new`] takes the caller's `Vec<Fq>` by value and classifies it in place.
pub type Assignment = SecretVec<Fq>;

/// A witness `w ∈ R_q^m`, on the host (a resident one lives in a backend; see `ResidentWitness`).
pub type Witness = SecretVec<Rq>;

impl<T: Copy + Default> SecretVec<T> {
    /// Classify `values`, taking ownership: Rust reuses the buffer in place (same layout), so no
    /// unclassified copy stays behind, and it is wiped when dropped. Rust does not promise that
    /// reuse; `tests/secret.rs` fails if it stops.
    pub fn new(values: Vec<T>) -> SecretVec<T> {
        SecretVec(values.into_iter().map(Secret).collect())
    }
    /// `n` zeros.
    pub fn zeros(n: usize) -> SecretVec<T> {
        SecretVec(alloc::vec![Secret(T::default()); n])
    }
    /// From values already secret.
    pub fn from_secrets(v: Vec<Secret<T>>) -> SecretVec<T> {
        SecretVec(v)
    }
    /// Pad with secret zeros up to `n` (an assignment up to `2^ℓ₁` columns). A buffer with room
    /// for `n` is padded in place. Any other is copied into one allocated at its final size, and
    /// the old one is wiped as it drops.
    pub(crate) fn padded(mut self, n: usize) -> SecretVec<T> {
        if self.0.len() >= n {
            return self;
        }
        if self.0.capacity() >= n {
            self.0.resize(n, Secret(T::default()));
            return self;
        }
        let mut out = Vec::with_capacity(n);
        out.extend_from_slice(&self.0);
        out.resize(n, Secret(T::default()));
        SecretVec(out)
    }
    /// Keep the first `n` entries; the rest stays in capacity and is wiped on drop.
    pub(crate) fn truncate(&mut self, n: usize) {
        self.0.truncate(n);
    }
    /// Make every entry public, at one of the points `Reason` names.
    pub(crate) fn declassify(mut self, why: Reason) -> Vec<T> {
        let _ = why;
        core::mem::take(&mut self.0).into_iter().map(|s| s.0).collect()
    }
}

impl Witness {
    /// A witness from `LaneRunState::export_witness`'s bytes (`decodeVec m`), decoded straight into
    /// a buffer that is wiped on drop, on an error too. Variable time only in where a malformed
    /// word sits; an honest export has none. `bytes` is the caller's to wipe.
    pub fn from_bytes(bytes: &[u8], m: usize) -> Result<Witness, codec::DecodeError> {
        codec::check_length(bytes, m, codec::RQ_BYTES)?;
        let mut w = SecretVec::zeros(m);
        codec::decode_rq_vec_into(bytes, w.0.iter_mut().map(|x| &mut x.0))?;
        Ok(w)
    }
}

impl SecretVec<Rq> {
    /// Constant-time equality with a public vector of the same length.
    pub(crate) fn ct_eq(&self, public: &[Rq]) -> Secret<Choice> {
        let eq = Choice::from((self.0.len() == public.len()) as u8);
        Secret(self.0.iter().zip(public).fold(eq, |acc, (a, b)| acc & ct_eq_rq(&a.0, b)))
    }
}

impl<T: Copy + Default + Send> SecretVec<T> {
    #[cfg(feature = "compress")]
    pub(crate) fn wipe_parallel(&mut self) {
        use rayon::prelude::*;
        let bytes = core::mem::size_of::<T>().max(1);
        let chunk = (256 * 1024 / bytes).max(1);
        if self.0.capacity() < 4 * chunk {
            return;
        }
        self.0.par_chunks_mut(chunk).for_each(|s| s.zeroize());
        self.0.spare_capacity_mut().par_chunks_mut(chunk).for_each(|s| s.zeroize());
        drop(core::mem::take(&mut self.0));
    }
}
impl<T: Copy + Default> Drop for SecretVec<T> {
    fn drop(&mut self) {
        #[cfg(feature = "std")]
        if self.0.capacity().saturating_mul(core::mem::size_of::<T>()) >= 1024 * 1024 {
            let flags = |name: &str| std::env::var_os(name).is_some();
            let sample = flags("PGL_WIPE_PROFILE").then(std::time::Instant::now);
            let (size, len, cap) = (core::mem::size_of::<T>(), self.0.len(), self.0.capacity());
            if flags("PGL_SLICE_WIPE") {
                self.0.as_mut_slice().zeroize();
                self.0.spare_capacity_mut().zeroize();
            } else {
                self.0.zeroize();
            }
            if let Some(begin) = sample {
                std::eprintln!("SCRUB element={size} len={len} capacity={cap} us={}", begin.elapsed().as_micros());
            }
            return;
        }
        self.0.zeroize();
    }
}

impl<T: Copy + Default> Deref for SecretVec<T> {
    type Target = [Secret<T>];
    fn deref(&self) -> &[Secret<T>] {
        &self.0
    }
}

impl<T: Copy + Default> DerefMut for SecretVec<T> {
    fn deref_mut(&mut self) -> &mut [Secret<T>] {
        &mut self.0
    }
}

impl<T: Copy + Default> FromIterator<Secret<T>> for SecretVec<T> {
    fn from_iter<I: IntoIterator<Item = Secret<T>>>(iter: I) -> SecretVec<T> {
        let iter = iter.into_iter();
        let (lower, upper) = iter.size_hint();
        let mut v = Vec::with_capacity(upper.unwrap_or(lower));
        v.extend(iter);
        SecretVec(v)
    }
}

impl<T: Copy + Default> fmt::Debug for SecretVec<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SecretVec(len {})", self.0.len())
    }
}
