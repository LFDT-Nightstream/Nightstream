//! # R_q = Z_q[X]/(X^64 + 1) and the challenge set C (`Foundations/Ring/Rq/Basic.lean`, `Foundations/Ring/Rq/Crt.lean`, `Implementation/Transcript/Encoding/Bytes.lean`)
//!
//! DR-022's ring. A ring element is 64 canonical coefficients; entry `i` is the coefficient of
//! `X^i`. It is a newtype, not a bare array, so it can carry the operators the generic
//! [`Ring`](crate::Ring) needs (the orphan rules forbid `impl Add for [Fq; 64]`).
//! Candidate B's zero-copy view of proof words as ring elements is given up for this; proof parts
//! are a few KB and are copied out.
//!
//! The degree `D = 64` is a compile-time constant. Every loop over coefficients has a fixed trip
//! count, so the compiler unrolls it and drops the bounds checks.
//!
//! Every operation here is branchless on coefficient values (the product branches on indices
//! only), so the prover's `Secret<Rq>` and the verifier's `Rq` share one implementation. `==`,
//! `is_challenge` and the norms' public forms are variable time and read public data only.

pub mod evaluations;
pub mod spectral;
mod toom;
pub use toom::{Toom8Pieces, Toom8Products};


use core::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

use crate::{E, Fq, Q};

/// The ring degree `N = D = 64`: `X^D = −1`.
pub const D: usize = 64;

/// DR-007's `B_C`: the challenge box's half-width, `C = [−B_C, B_C]^D` (DR-022).
pub const B_C: u64 = 2;

/// `log2(D)`: the number of sum-check variables that index a coefficient (`ℓ₀ = 6`, DR-003).
pub const LOG_SLOTS: usize = 6;

const _: () = assert!(1 << LOG_SLOTS == D);

/// Half the degree: `X^64 + 1 = (X^32 − r)(X^32 + r)` with `r^2 = −1`.
const H: usize = D / 2;

const fn mul_mod(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % Q as u128) as u64
}

const fn pow_mod(mut base: u64, mut e: u64) -> u64 {
    let mut acc = 1;
    while e > 0 {
        if e & 1 == 1 {
            acc = mul_mod(acc, base);
        }
        base = mul_mod(base, base);
        e >>= 1;
    }
    acc
}

const fn fq(v: u64) -> Fq {
    match Fq::from_canonical(v) {
        Some(x) => x,
        None => panic!("not canonical"),
    }
}

/// `r = 2^((q−1)/4)`, a square root of −1: 2 is a non-square because `q ≡ 5 (mod 8)`.
const R: u64 = pow_mod(2, (Q - 1) / 4);
const _: () = assert!(mul_mod(R, R) == Q - 1);
/// `1/2`.
const HALF: Fq = fq(Q / 2 + 1);
/// `1/(2r) = −r/2`, since `1/r = −r`.
const HALF_OVER_R: Fq = fq(mul_mod(Q - R, Q / 2 + 1));
// Lean's `crtR`, `crtHalf` and `crtHalfOverR` (`Foundations/Ring/Rq/Crt.lean`).
const _: () = assert!(R == 2_296_021_864_060_584_341);
const _: () = assert!(HALF.get() == 9_223_372_036_854_775_779);
const _: () = assert!(HALF_OVER_R.get() == 8_075_361_104_824_483_608);

/// An element of `R_q`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Rq([Fq; D]);

/// Zero. Written out because `[T; N]` derives `Default` only up to `N = 32`.
impl Default for Rq {
    fn default() -> Rq {
        Rq::ZERO
    }
}

impl Rq {
    pub const ZERO: Rq = Rq([Fq::ZERO; D]);
    pub const ONE: Rq = Rq::constant(Fq::ONE);

    /// From its 64 coefficients, `X^0` first.
    pub const fn from_coeffs(c: [Fq; D]) -> Rq {
        Rq(c)
    }

    /// `constC c`: the constant ring element `c`.
    pub const fn constant(c: Fq) -> Rq {
        let mut r = [Fq::ZERO; D];
        r[0] = c;
        Rq(r)
    }

    /// The coefficients, `X^0` first.
    pub const fn coeffs(&self) -> &[Fq; D] {
        &self.0
    }

    /// The coefficients, to write in place: any 64 canonical words are a ring element. The codec
    /// decodes into a caller's element through it, and the key's rejection writes each element.
    pub fn coeffs_mut(&mut self) -> &mut [Fq; D] {
        &mut self.0
    }

    /// Coefficient `i` (a structural index).
    pub fn coeff(&self, i: usize) -> Fq {
        self.0[i]
    }

    /// `self += a · b`: the inner step of every ring dot product, through [`Products`] like the
    /// commitment's sums, so every product in the crate is one function. Any algorithm gives the
    /// same bytes because outputs are canonical.
    pub fn mul_acc(&mut self, a: &Rq, b: &Rq) {
        let (mut x, mut y) = (Pieces::ZERO, Pieces::ZERO);
        a.pieces(&mut x);
        b.pieces(&mut y);
        let mut p = Products::ZERO;
        p.add(&x, &y);
        *self += p.value();
    }

    /// The element as [`Products`] multiplies it, written into `out`: the halves
    /// `a_i ± r a_{i+32}`, then their pieces.
    pub fn pieces(&self, out: &mut Pieces) {
        for (h, half) in self.crt_halves().iter().enumerate() {
            for (a, part) in parts::<H, { H / 2 }>(half).iter().enumerate() {
                for (b, quarter) in parts::<{ H / 2 }, { H / 4 }>(part).iter().enumerate() {
                    for (c, piece) in parts::<{ H / 4 }, PIECE>(quarter).iter().enumerate() {
                        out.0[h][9 * a + 3 * b + c] = piece.map(Fq::get);
                    }
                }
            }
        }
    }

    fn crt_halves(&self) -> [[Fq; H]; 2] {
        let r = fq(R);
        let mut h0 = [Fq::ZERO; H];
        let mut h1 = [Fq::ZERO; H];
        for i in 0..H {
            let a = self.0[i];
            let t = r * self.0[i + H];
            h0[i] = a + t;
            h1[i] = a - t;
        }
        [h0, h1]
    }

    fn from_crt_products(product: impl Fn(usize) -> [Fq; 2 * H - 1]) -> Rq {
        let half = |h: usize, r: Fq| {
            let p = product(h);
            let mut out: [Fq; H] = core::array::from_fn(|i| p[i]);
            for i in 0..H - 1 {
                out[i] += r * p[i + H];
            }
            out
        };
        let (u, v) = (half(0, fq(R)), half(1, -fq(R)));
        let mut c = [Fq::ZERO; D];
        for i in 0..H {
            c[i] = (u[i] + v[i]) * HALF;
            c[i + H] = (u[i] - v[i]) * HALF_OVER_R;
        }
        Rq(c)
    }

    /// `scale c x`: every coefficient times the scalar `c` (64 multiplications, not a ring product).
    pub fn scale(&self, c: Fq) -> Rq {
        Rq(core::array::from_fn(|i| c * self.0[i]))
    }

    /// `thetaC`: `Σ_t a_t 3^t mod q`, the ring-to-field map of DR-010's encoding and of `claimValC`.
    pub fn theta(&self) -> Fq {
        self.0.iter().rev().fold(Fq::ZERO, |acc, c| acc * Fq::reduce(3) + *c)
    }

    /// `θ(a_0) + θ(a_1)·u`: two ring elements read as one element of E (`claimValC`).
    pub fn theta_pair(a0: &Rq, a1: &Rq) -> E {
        E { re: a0.theta(), im: a1.theta() }
    }

    /// The centred coefficients (`centre`, `ZMod.valMinAbs`). Branchless per coefficient.
    pub fn centred(&self) -> [i64; D] {
        core::array::from_fn(|i| self.0[i].centre())
    }

    /// `infNorm`: the largest `|centre|`, by a branchless max. The prover's secret form is
    /// `Secret<Rq>::inf_norm_le`, which never produces the norm itself.
    pub fn inf_norm(&self) -> u64 {
        self.0.iter().fold(0u64, |m, c| {
            let x = c.abs_centre();
            let gt = (m.wrapping_sub(x) >> 63).wrapping_neg(); // all ones iff x > m (both < 2^63)
            (x & gt) | (m & !gt)
        })
    }

    /// `oneNorm`: `Σ |centre|`, which can exceed 2^64 (up to about 2^69).
    pub fn one_norm(&self) -> u128 {
        self.0.iter().map(|c| c.abs_centre() as u128).sum()
    }

    /// `isChallenge`: every centred coefficient lies in `[−B_C, B_C]`. Variable time; public input
    /// only.
    pub fn is_challenge(&self) -> bool {
        self.0.iter().all(|c| c.abs_centre() <= B_C)
    }
}

impl Add for Rq {
    type Output = Rq;
    fn add(self, rhs: Rq) -> Rq {
        Rq(core::array::from_fn(|i| self.0[i] + rhs.0[i]))
    }
}
impl Sub for Rq {
    type Output = Rq;
    fn sub(self, rhs: Rq) -> Rq {
        Rq(core::array::from_fn(|i| self.0[i] - rhs.0[i]))
    }
}
impl Neg for Rq {
    type Output = Rq;
    fn neg(self) -> Rq {
        Rq(core::array::from_fn(|i| -self.0[i]))
    }
}
impl Mul for Rq {
    type Output = Rq;
    /// Modulo `X^64 + 1`.
    fn mul(self, rhs: Rq) -> Rq {
        let mut acc = Rq::ZERO;
        acc.mul_acc(&self, &rhs);
        acc
    }
}
impl AddAssign for Rq {
    fn add_assign(&mut self, rhs: Rq) {
        *self = *self + rhs;
    }
}
impl SubAssign for Rq {
    fn sub_assign(&mut self, rhs: Rq) {
        *self = *self - rhs;
    }
}

/// The squeezed elements one challenge reads (DR-023). `q^5 / 5^64 > 2^171`, so a challenge's law
/// is within `2^−173` of the uniform law on `C` (Lean `v1_drawDistance_lt`). Four would give about
/// `2^−109`.
pub const DRAW: usize = 5;

/// A natural number below `q^5 < 2^320`, as five 64-bit words, least significant first. It holds
/// `Σ_k x_k q^k` for a challenge's draw and for the recursion circuit's `ofLimbs` (`Expr.ofLimbs`).
/// Variable time; for public input only.
///
/// Adapted from SuperNeo's `decode_pi_rlc_coefficients`
/// (`crates/neo-reductions/src/common/pi_rlc_sampler.rs`, Apache-2.0).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct U320([u64; DRAW]);

impl U320 {
    /// `Σ_k limbs[k] · q^k`, by Horner's rule from the top limb.
    pub fn from_limbs(limbs: &[Fq; DRAW]) -> U320 {
        let mut words = [0u64; DRAW];
        for limb in limbs.iter().rev() {
            let mut carry = u128::from(limb.get());
            for word in &mut words {
                let product = u128::from(*word) * u128::from(Q) + carry;
                *word = product as u64;
                carry = product >> 64;
            }
        }
        U320(words)
    }

    /// `v`.
    pub const fn from_u64(v: u64) -> U320 {
        let mut words = [0u64; DRAW];
        words[0] = v;
        U320(words)
    }

    /// Replaces the number by its quotient by `d` and returns the remainder. `d` is not 0.
    pub fn div_rem(&mut self, d: u64) -> u64 {
        let mut remainder = 0u128;
        for word in self.0.iter_mut().rev() {
            let dividend = (remainder << 64) | u128::from(*word);
            *word = (dividend / u128::from(d)) as u64;
            remainder = dividend % u128::from(d);
        }
        remainder as u64
    }
}

/// An element of the challenge set `C = [−2, 2]^64`, as a ring element. Every challenge comes from
/// [`Challenge::from_draw`] (the sponge's kind-C sample), so the coefficients are in range by
/// construction. Public.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Challenge(Rq);

impl Challenge {
    /// `challengeOfDraw` (DR-023), SuperNeo's decoder: with `n = Σ_k x_k q^k`, coefficient `h`
    /// is digit `h` of `n` in base 5, minus 2. The first 64 digits of `n` are those of
    /// `n mod 5^64`. Variable time; challenges are public.
    pub fn from_draw(draw: &[Fq; DRAW]) -> Challenge {
        let base = 2 * B_C + 1;
        let mut n = U320::from_limbs(draw);
        Challenge(Rq(core::array::from_fn(|_| Fq::from_i64(n.div_rem(base) as i64 - B_C as i64))))
    }

    /// The challenge as a ring element.
    pub const fn ring(&self) -> &Rq {
        &self.0
    }

    /// Centred coefficients in `[-2, 2]^64`. Public input only.
    pub fn centred_coeffs(&self) -> [i8; D] {
        core::array::from_fn(|j| self.0.coeff(j).centre() as i8)
    }
}

// --- The ring product: the two factors of `X^64 + 1`, and Karatsuba on each half -----------------

/// A half's pieces after three levels of Karatsuba's split (`Foundations/Ring/Rq/Crt.lean`, `karaLeaf`).
const PIECES: usize = 27;
/// The words of a piece, `32 / 2^3`.
const PIECE: usize = H / 8;
/// The slots of a piece's product, `2 · 4 − 1`.
const SLOTS: usize = 2 * PIECE - 1;

/// An element as [`Products`] multiplies it: `a mod (X^32 − r)` and `a mod (X^32 + r)`, each split
/// three times by Karatsuba into 27 pieces of 4 canonical words. Piece `9a + 3b + c` has path `[a, b, c]`,
/// where part 0 is the low half, part 1 the high half and part 2 their sum modulo `q` (Lean's
/// `karaLeaf [a, b, c] 32`). The sums are reduced, so every word is below `q` and every word product
/// below `2^128`.
#[derive(Clone, Copy)]
pub struct Pieces([[[u64; PIECE]; PIECES]; 2]);

impl Pieces {
    pub const ZERO: Pieces = Pieces([[[0; PIECE]; PIECES]; 2]);
}

/// A sum of ring products, unreduced: for each half and piece, the 7 slots of the pieces'
/// convolution, each as 128 bits and a count of wraps.
///
/// `X^64 + 1 = (X^32 − r)(X^32 + r)` with `r² = −1`, so a product is the pair of products modulo
/// each factor, joined by the Chinese remainder theorem. Three levels of Karatsuba take each half's
/// 32 by 32 convolution as 27 of 4 by 4, 432 word products against 1024, and the commitment adds a
/// whole piece of columns into one sum before it reduces. A slot takes at most 4 products a pair,
/// and over up to `2^49` pairs its count stays below `2^51`, within the bound of `Fq::reduce_wide`.
/// The value is the sum of the products (Lean's `crt_kara_sum` with leaf width 4 and depth 3).
#[derive(Clone, Copy)]
pub struct Products {
    lo: [[[u128; SLOTS]; PIECES]; 2],
    hi: [[[u64; SLOTS]; PIECES]; 2],
}

/// Zero, as `SecretVec` needs.
impl Default for Products {
    fn default() -> Products {
        Products::ZERO
    }
}

impl Products {
    pub const ZERO: Products = Products { lo: [[[0; SLOTS]; PIECES]; 2], hi: [[[0; SLOTS]; PIECES]; 2] };

    /// `self += a · b`, unreduced: each piece's 16 word products into its 7 slots.
    /// A reduction per product costs more, and on x86_64 its selects become jumps
    /// (`crates/DESIGN.md`, open question 8).
    #[inline(always)]
    pub fn add(&mut self, a: &Pieces, b: &Pieces) {
        for h in 0..2 {
            for c in 0..PIECES {
                add_piece(&mut self.lo[h][c], &mut self.hi[h][c], &a.0[h][c], &b.0[h][c]);
            }
        }
    }

    /// The sum, reduced: each slot once, Karatsuba's three joins, each half folded back by
    /// `X^32 = ±r` (slot 63 is empty), and the halves joined, the low half `(u + v)/2` and the high
    /// half `(u − v)/(2r)`.
    pub fn value(&self) -> Rq {
        Rq::from_crt_products(|h| {
            let slots = |c: usize| -> [Fq; SLOTS] { core::array::from_fn(|t| Fq::reduce_wide(self.lo[h][c][t], self.hi[h][c][t])) };
            let quarter = |a: usize| -> [Fq; H / 2 - 1] { join([slots(3 * a), slots(3 * a + 1), slots(3 * a + 2)]) };
            let part = |a: usize| -> [Fq; H - 1] { join([quarter(3 * a), quarter(3 * a + 1), quarter(3 * a + 2)]) };
            join([part(0), part(1), part(2)])
        })
    }
}

/// Sum each slot in registers and update it once (Lean's `lazy_tile`).
#[inline(always)]
fn add_piece(lo: &mut [u128; SLOTS], hi: &mut [u64; SLOTS], x: &[u64; PIECE], y: &[u64; PIECE]) {
    let (x, y) = (*x, *y);
    for t in 0..SLOTS {
        let (mut sum, mut wraps) = (0u128, 0u64);
        for (i, &xi) in x.iter().enumerate() {
            if t >= i && t - i < PIECE {
                let (s, wrapped) = sum.overflowing_add(xi as u128 * y[t - i] as u128);
                sum = s;
                wraps += wrapped as u64;
            }
        }
        let (s, wrapped) = lo[t].overflowing_add(sum);
        lo[t] = s;
        hi[t] += wraps + wrapped as u64;
    }
}

/// Karatsuba's three parts of `u`: its low half, its high half and their sum (`karaPart`).
#[inline(always)]
fn parts<const N: usize, const M: usize>(u: &[Fq; N]) -> [[Fq; M]; 3] {
    [core::array::from_fn(|i| u[i]), core::array::from_fn(|i| u[i + M]), core::array::from_fn(|i| u[i] + u[i + M])]
}

/// Karatsuba's join (`karaJoin`): from `p₀ = x₀y₀`, `p₁ = x₁y₁` and `p_s = (x₀ + x₁)(y₀ + y₁)`, each
/// `N = 2m − 1` slots, the `2N + 1` slots of `p₀ + X^m (p_s − p₀ − p₁) + X^{2m} p₁`.
#[inline(always)]
fn join<const N: usize, const OUT: usize>(p: [[Fq; N]; 3]) -> [Fq; OUT] {
    let m = N.div_ceil(2);
    let mut out = [Fq::ZERO; OUT];
    for t in 0..N {
        out[t] += p[0][t];
        out[t + m] += p[2][t] - p[0][t] - p[1][t];
        out[t + 2 * m] += p[1][t];
    }
    out
}
