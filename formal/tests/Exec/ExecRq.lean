import ProtogaLattice
import ProtogaLattice.Foundations.Ring.Rq.Evaluations
import tests.Meta.AxiomAudit
import tests.V1.Nega64

/-!
# The executable ring `R_q` and its byte interfaces

Each `def … : Prop` states a claim about the executable carrier `RqC q N` of `Foundations.Ring.Rq.Basic`, the
`N` coefficients of `ℤ_q[X]/(X^N + 1)`, and the byte functions of `Implementation.Transcript.Encoding.Bytes`,
against Mathlib notions: `ZMod`, `ZMod.valMinAbs`, `AdjoinRoot (X^N + 1)` through
`tests/V1/Nega64.lean`'s `PolyN` and `elN`, `Matrix.mulVec`, lists of `UInt8`. As in
`tests/V1/Nega64.lean`, norm models and challenge sets are the one exception. A coefficient `a : Fin q` enters `ZMod q` as `(a.val : ZMod q)`. Each `theorem`
proves its target from the library. Paper line numbers refer to
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

The `#guard` lines evaluate the executable functions at v1 (`q = 2^64 − 59`, `N = 64`). They
are tests, not proofs.
-/

namespace ProtogaLattice.Tests.ExecRq

open Finset ProtogaLattice.Math ProtogaLattice.Exec ProtogaLattice.Tests.Nega64
open scoped Matrix

instance fact_one_lt_q : Fact (1 < 2 ^ 64 - 59) :=
  ⟨by norm_num⟩

/-! ## DR-022: the executable ring is `ℤ_q[X]/(X^N + 1)` -/

/-- DR-022: `RqC q N` is a commutative ring isomorphic to `ℤ_q[X]/(X^N + 1)` by
`x ↦ ∑_i x_i θ^i`. The instance's product is `RqC.mulCoeff`, and coefficient `k` of a product is
`∑_{i,j} x_i y_j s_{i+j,k}`, where `θ^{i+j}` contributes `s_{i+j,k}`: `1` at `i + j = k` and `−1`
at `i + j = k + N`, since `θ^N = −1`. -/
def RqCRing : Prop :=
  ∀ (q N : ℕ) [Fact (1 < q)] [NeZero N],
    (∃ e : RqC q N ≃+* PolyN (ZMod q) N,
      ∀ x : RqC q N, e x = elN (ZMod q) N fun i => ((x.coeff i).val : ZMod q)) ∧
    ∀ x y : RqC q N, x * y = RqC.ofFn (RqC.mulCoeff x y) ∧ ∀ k : Fin N,
      ((RqC.mulCoeff x y k).val : ZMod q) =
        ∑ i : Fin N, ∑ j : Fin N, ((x.coeff i).val : ZMod q) * ((y.coeff j).val : ZMod q) *
          (((if (i : ℕ) + j = k then 1 else if (i : ℕ) + j = k + N then -1 else 0 : ℤ)) : ZMod q)

theorem rqCRing : RqCRing := by
  intro q N _ _
  refine ⟨⟨RqC.equivRq, fun x => ?_⟩, fun x y => ⟨rfl, fun k => ?_⟩⟩
  · rw [elN_eq_cf_symm, RqC.equivRq_apply]
    rfl
  · have h := RqC.zcoeff_mul x y k
    rw [RqC.mul_def, RqC.zcoeff_ofFn] at h
    exact h

/-! ## Sections 2.1 and 2.4: norms -/

/-- Sections 2.1 and 2.4: `infNorm` and `oneNorm` are the centred `ℓ∞` and `ℓ1` norms, `centre`
is `ZMod.valMinAbs`, and they form a norm model of `RqC q N` with the centred `ℓ∞` norm and an
operator norm at most `‖·‖_1` (DR-022). -/
def RqCNorms : Prop :=
  ∀ (q N : ℕ) [Fact (1 < q)] [NeZero N],
    (∃ M : NormModel (RqC q N), (∀ x, M.norm x = RqC.infNorm x) ∧
      ∀ x, M.opNorm x ≤ RqC.oneNorm x) ∧
    ∀ x : RqC q N,
      RqC.infNorm x = (univ.sup fun i => ((x.coeff i).val : ZMod q).valMinAbs.natAbs) ∧
      RqC.oneNorm x = ∑ i, ((x.coeff i).val : ZMod q).valMinAbs.natAbs ∧
      ∀ i, centre (x.coeff i) = ((x.coeff i).val : ZMod q).valMinAbs

theorem rqCNorms : RqCNorms := by
  intro q N _ _
  refine ⟨⟨rqcNorm q N, fun x => rfl, fun x => ?_⟩, fun x => ⟨?_, ?_, fun i => ?_⟩⟩
  · rw [rqcNorm_opNorm, RqC.oneNorm_eq_negaOneNorm]
    exact negaOpNorm_le _
  · rw [RqC.infNorm_eq]
    rfl
  · rw [RqC.oneNorm_eq]
    rfl
  · exact centre_eq_valMinAbs _

/-- DR-022 at v1: `RqC (2^64 − 59) 64` has a norm model with the executable `ℓ∞` norm and a
strong sampling set with `T = 128` and `5^64` elements, whose members are exactly the elements
that pass `isChallenge`, those with every centred coefficient in `[−2, 2]`. -/
def V1ChallengesC : Prop :=
  ∃ (M : NormModel (RqC (2 ^ 64 - 59) 64)) (Ch : ChallengeSet M),
    (∀ x, M.norm x = RqC.infNorm x) ∧ (∀ x, M.opNorm x ≤ RqC.oneNorm x) ∧
    (∀ x, x ∈ Ch.C ↔ RqC.isChallenge x = true) ∧
    (∀ x : RqC (2 ^ 64 - 59) 64, RqC.isChallenge x = true ↔
      ∀ i, -2 ≤ ((x.coeff i).val : ZMod (2 ^ 64 - 59)).valMinAbs ∧
        ((x.coeff i).val : ZMod (2 ^ 64 - 59)).valMinAbs ≤ 2) ∧
    Ch.T = 128 ∧ Ch.C.card = 5 ^ 64

-- Unifying `Params.v1Modulus` with the literal `2 ^ 64 - 59` recurses deeply.
set_option maxRecDepth 4000 in
theorem v1ChallengesC : V1ChallengesC :=
  ⟨rqcNorm Params.v1Modulus 64, v1ChallengeSet, fun _ => rfl,
    fun x => by erw [rqcNorm_opNorm, RqC.oneNorm_eq_negaOneNorm]; exact negaOpNorm_le _,
    mem_v1ChallengeSet, RqC.isChallenge_iff, v1ChallengeSet_T, card_v1ChallengeSet⟩

/-! ## ERR-PGL-011: signed digits -/

/-- Section 5.3 (line 607), D.5 (line 1387) and ERR-PGL-011: digit `j` of `RqC.digits b k x` has
coefficient `sign(z) · d` at `X^i`, where `z` is the centred coefficient `x_i` and `d` is
`⌊|z|/b^j⌋ mod b`, or `⌊|z|/b^j⌋` for the top digit `j = k − 1`. For `k > 0` the digits
recompose `x`, and if `‖x‖_∞ ≤ γ` with `b^k ≥ γ + 1`, every digit has `‖x_j‖_∞ ≤ b − 1`. -/
def RqCSignedDigits : Prop :=
  ∀ (q N : ℕ) [Fact (1 < q)] [NeZero N] (b k : ℕ) (x : RqC q N),
    (∀ (j : Fin k) (i : Fin N),
      let z := ((x.coeff i).val : ZMod q).valMinAbs
      let d : ℕ := if (j : ℕ) + 1 = k then z.natAbs / b ^ (j : ℕ) else z.natAbs / b ^ (j : ℕ) % b
      (((RqC.digits b k x j).coeff i).val : ZMod q) =
        (((if z < 0 then -(d : ℤ) else (d : ℤ)) : ℤ) : ZMod q)) ∧
    (0 < k → ∑ j : Fin k, (b : RqC q N) ^ (j : ℕ) * RqC.digits b k x j = x) ∧
    ∀ γ : ℕ, RqC.infNorm x ≤ γ → γ + 1 ≤ b ^ k → ∀ j, RqC.infNorm (RqC.digits b k x j) ≤ b - 1

theorem rqCSignedDigits : RqCSignedDigits := by
  intro q N _ _ b k x
  refine ⟨fun j i => ?_, fun hk => RqC.sum_digits b k hk x,
    fun γ hx hb j => RqC.infNorm_digits_le hx hb j⟩
  exact RqC.zcoeff_digits b k x j i

/-- The same entrywise on a vector `w` of ring elements, the decomposition
`w = ∑_j b^j w_j` with `‖w_j‖ ≤ b − 1` that PGL-Boot's completeness assumes. -/
def RqCVecDigits : Prop :=
  ∀ (q μ m : ℕ) [Fact (1 < q)] [NeZero μ] (b k γ : ℕ) (w : Fin m → RqC q μ),
    (∀ c, RqC.infNorm (w c) ≤ γ) → γ + 1 ≤ b ^ k →
      (0 < k → ∑ j : Fin k, (b : RqC q μ) ^ (j : ℕ) • RqC.vecDigits b k w j = w) ∧
      ∀ j c, RqC.infNorm (RqC.vecDigits b k w j c) ≤ b - 1

theorem rqCVecDigits : RqCVecDigits := by
  intro q μ m _ _ b k γ w hw hb
  exact ⟨fun hk => RqC.sum_vecDigits b k hk w, fun j c => RqC.infNorm_digits_le (hw c) hb j⟩

/-! ## Codecs -/

/-- Ring elements as `N` little-endian 8-byte words of canonical coefficients, for `q ≤ 2^64`:
the layout, `decode bs = some x` exactly when `encode x = bs` (so `decode` inverts `encode` and
encodings are unique), `decode` succeeds exactly on `8N` bytes whose words are all below `q`, and
vectors are concatenations with the same inverse property. -/
def RqCCodec : Prop :=
  ∀ q N : ℕ, q ≤ 2 ^ 64 →
    (∀ x : RqC q N, (RqC.encode x).length = 8 * N ∧
      ∀ (i : Fin N) (t : Fin 8), (RqC.encode x)[8 * (i : ℕ) + t]? =
        some (UInt8.ofNat ((x.coeff i).val / 256 ^ (t : ℕ)))) ∧
    (∀ (bs : List UInt8) (x : RqC q N), RqC.decode bs = some x ↔ RqC.encode x = bs) ∧
    (∀ bs : List UInt8, (∃ x : RqC q N, RqC.decode bs = some x) ↔ bs.length = 8 * N ∧
      ∀ i : Fin N, ((bs.drop (8 * i)).take 8).foldr (fun b acc => b.toNat + 256 * acc) 0 < q) ∧
    ∀ (n : ℕ) (v : Fin n → RqC q N),
      RqC.encodeVec v = (List.ofFn fun c => RqC.encode (v c)).flatten ∧
      ∀ bs : List UInt8, RqC.decodeVec n bs = some v ↔ RqC.encodeVec v = bs

theorem rqCCodec : RqCCodec := by
  intro q N hq
  refine ⟨fun x => ⟨RqC.length_encode x, RqC.getElem?_encode x⟩, RqC.decode_eq_some_iff hq,
    RqC.decode_isSome_iff, fun n v => ⟨rfl, fun bs => RqC.decodeVec_eq_some_iff hq bs v⟩⟩

/-! ## Section 2.6: Ajtai commitments -/

/-- Section 2.6: the executable commitment is `A *ᵥ w` over `RqC q N`, and the ring isomorphism
carries it to the commitment of the images; a matrix is its row-major list of `κ m` entries,
entry `i m + j` being `A i j`. -/
def RqCCommit : Prop :=
  ∀ (q μ κ m : ℕ) [Fact (1 < q)] [NeZero μ] (A : Matrix (Fin κ) (Fin m) (RqC q μ))
    (w : Fin m → RqC q μ),
    RqC.commit A w = A *ᵥ w ∧
    (∀ i, RqC.equivRq (RqC.commit A w i) = (A.map RqC.equivRq *ᵥ fun j => RqC.equivRq (w j)) i) ∧
    (rowMajor A).length = κ * m ∧
    (∀ (i : Fin κ) (j : Fin m), (rowMajor A)[(i : ℕ) * m + j]? = some (A i j)) ∧
    RqC.ofRowMajor κ m (rowMajor A) = A

theorem rqCCommit : RqCCommit := by
  intro q μ κ m _ _ A w
  exact ⟨RqC.commit_eq_mulVec A w, RqC.toRq_commit A w, length_rowMajor A, getElem?_rowMajor A,
    RqC.ofRowMajor_rowMajor A⟩

/-! ## DR-029: the ring product through the two factors of `X^64 + 1`, with Karatsuba -/

/-- The ring product as Rust computes it: in any commutative ring, for `s² = −1` and `k < H`, the
product modulo `X^{2H} + 1` reduced modulo `X^H − s` is the linear convolution of the reduced
factors folded back by `X^H = s`, and Karatsuba's split at `m` gives the convolution of `2m`
entries from those of the parts' `m`; at v1, Rust's `R`, `HALF` and `HALF_OVER_R` satisfy
`r² = −1`, `2 · half = 1` and `2r · halfOverR = 1`, and for any columns `c`, coefficient `k` of
`∑_c a_c * b_c` in `R_q` is the join by `HALF` and `HALF_OVER_R` of the halves at `±r`, each the
fold back by `X^32 = ±r` of three levels of Karatsuba's join of the residues of the natural slot sums
of the 4-word leaves, with slot 63 of each joined half empty; and a slot's lazy sum of products below `2^128` is
exact, and over at most `2^49` columns of those leaves its count of wraps stays below `2^51`; and a
tile's lazy sum of its products, added to a slot once with its carry, leaves the slot as the products
added one at a time do. -/
def RqCCrtProduct : Prop :=
  (∀ (R : Type) [CommRing R] (H : ℕ) (s : R), s * s = -1 → ∀ (x y : ℕ → R) (k : ℕ), k < H →
    halveN H s (negaN (2 * H) x y) k = foldBack H s (convN H (halveN H s x) (halveN H s y)) k) ∧
  (∀ (R : Type) [CommRing R] (m : ℕ) (x y : ℕ → R) (t : ℕ),
    convN (2 * m) x y t =
      karaJoin m (convN m (karaPart 0 m x) (karaPart 0 m y)) (convN m (karaPart 1 m x) (karaPart 1 m y))
        (convN m (karaPart 2 m x) (karaPart 2 m y)) t) ∧
  toZ crtR * toZ crtR = -1 ∧ 2 * toZ crtHalf = 1 ∧ 2 * toZ crtR * toZ crtHalfOverR = 1 ∧
  (∀ (ι : Type) (s : Finset ι) (a b : ι → RqC Params.v1Modulus 64) (k : Fin 64),
    (∑ c ∈ s, a c * b c).zcoeff k =
      crtJoin 32 (toZ crtHalf) (toZ crtHalfOverR)
        (foldBack 32 (toZ crtR) (karaUp 3 32 fun p t =>
          ((∑ c ∈ s, convNat 4 (leafWords (toZ crtR) p (a c)) (leafWords (toZ crtR) p (b c)) t : ℕ) :
            ZMod Params.v1Modulus)))
        (foldBack 32 (-toZ crtR) (karaUp 3 32 fun p t =>
          ((∑ c ∈ s, convNat 4 (leafWords (-toZ crtR) p (a c)) (leafWords (-toZ crtR) p (b c)) t : ℕ) :
            ZMod Params.v1Modulus))) k) ∧
  (∀ (ι : Type) (s : Finset ι) (σ : ZMod Params.v1Modulus) (a b : ι → RqC Params.v1Modulus 64),
    karaUp 3 32 (fun p t =>
      ((∑ c ∈ s, convNat 4 (leafWords σ p (a c)) (leafWords σ p (b c)) t : ℕ) : ZMod Params.v1Modulus)) 63 = 0) ∧
  (∀ (xs : List ℕ), (xs.foldl lazyStep (0, 0)).1 + 2 ^ 128 * (xs.foldl lazyStep (0, 0)).2 = xs.sum) ∧
  (∀ (ι : Type) (s : Finset ι), s.card ≤ 2 ^ 49 → ∀ (u v : ι → ℕ → ℕ), (∀ c i, u c i < Params.v1Modulus) →
    (∀ c j, v c j < Params.v1Modulus) → ∀ (t : ℕ) (xs : List ℕ), xs.sum = ∑ c ∈ s, convNat 4 (u c) (v c) t →
      (xs.foldl lazyStep (0, 0)).2 < 2 ^ 51) ∧
  (∀ (s : ℕ × ℕ), s.1 < 2 ^ 128 → ∀ (xs : List ℕ),
    ((s.1 + (xs.foldl lazyStep (0, 0)).1) % 2 ^ 128,
      s.2 + (xs.foldl lazyStep (0, 0)).2 + (s.1 + (xs.foldl lazyStep (0, 0)).1) / 2 ^ 128) =
      xs.foldl lazyStep s)

theorem rqCCrtProduct : RqCCrtProduct :=
  ⟨fun _ _ _ s hs x y _ hk => negaN_halve s hs x y hk, fun _ _ m x y t => convN_kara m x y t,
    crtR_mul_self, two_mul_crtHalf, two_mul_crtR_mul_crtHalfOverR,
    fun _ s a b k => crt_kara_v1 s a b k, fun _ s σ a b => crt_kara_top_v1 s σ a b,
    fun xs => by simpa using lazy_sum xs (0, 0),
    fun _ s hs u v hu hv t xs hxs => slot_wraps_lt_v1 s hs u v hu hv t xs hxs,
    fun s hs xs => lazy_tile s hs xs⟩

/-! ## The Toom-8 × Toom-4 ring dot product -/

open Toom8x4 in
/-- At v1's `q = 2^64 − 59`, `preparePieces` produces 210 `u64` words congruent to the two CRT
halves' projective evaluations, and any schedule of their products for `n ≤ toom8MaxProducts`
recovers `∑_c a_c * b_c` in `R_q`.
For each lane, every intended `u128` carry is accounted for, the bounded high counters remain
representable in `u64` without overflow, and `foldWide` returns the canonical residue `< q`.
The lane holds `(sum % 2^128, sum / 2^128)` independently of the order of its products.
For canonical `lo` and `hi`, `tFold hi < 9 q` and the two half words represent `lo ± r · hi`.
The shift biases exceed the subtracted odd sums and the inputs to `residueWord` stay below `2^121`.
Interpolation at `POINTS_8` and `POINTS_4`, folding by `X^32 = ±r` and joining the halves
recover each coefficient of the sum. -/
def Toom8x4CrtDot : Prop :=
  Params.v1Modulus = 2 ^ 64 - 59 ∧ toom8MaxProducts = 5299265749413833 ∧
  (∀ v : ℕ, v < 2 ^ 121 →
    v / 2 ^ 64 * 59 < 2 ^ 63 ∧ residueWord v < 2 ^ 64 ∧
      ((residueWord v : ℕ) : ZMod Params.v1Modulus) = (v : ZMod Params.v1Modulus)) ∧
  (∀ lo hi : ℕ, lo < Params.v1Modulus → hi < Params.v1Modulus →
    tFold hi < 9 * Params.v1Modulus ∧
    lo + tFold hi < 2 ^ 121 ∧ lo + 9 * Params.v1Modulus - tFold hi < 2 ^ 121 ∧
    ((residueWord (lo + tFold hi) : ℕ) : ZMod Params.v1Modulus) =
      (lo : ZMod Params.v1Modulus) + toZ crtR * (hi : ZMod Params.v1Modulus) ∧
    ((residueWord (lo + 9 * Params.v1Modulus - tFold hi) : ℕ) : ZMod Params.v1Modulus) =
      (lo : ZMod Params.v1Modulus) + (-toZ crtR) * (hi : ZMod Params.v1Modulus)) ∧
  (∀ x : Fin 8 → ℕ, (∀ i, x i < 2 ^ 64) →
    let even := x 0 + x 2 + (x 4 + x 6)
    let odd := x 1 + x 3 + (x 5 + x 7)
    let f : ℕ → ZMod Params.v1Modulus := fun j =>
      if h : j < 8 then (x ⟨j, h⟩ : ZMod Params.v1Modulus) else 0
    odd < 5 * Params.v1Modulus ∧ even + odd < 2 ^ 121 ∧
    even + 5 * Params.v1Modulus - odd < 2 ^ 121 ∧
    ((residueWord (even + odd) : ℕ) : ZMod Params.v1Modulus) = projEval 7 f (1, 1) ∧
    ((residueWord (even + 5 * Params.v1Modulus - odd) : ℕ) : ZMod Params.v1Modulus) =
      projEval 7 f (-1, 1)) ∧
  (∀ S : ℕ, S ≤ 3 → ∀ x : Fin 8 → ℕ, (∀ i, x i < 2 ^ 64) →
    let even := (x 0 + x 2 * 2 ^ (2 * S)) + (x 4 + x 6 * 2 ^ (2 * S)) * 2 ^ (4 * S)
    let odd := ((x 1 + x 3 * 2 ^ (2 * S)) + (x 5 + x 7 * 2 ^ (2 * S)) * 2 ^ (4 * S)) * 2 ^ S
    let bias := Params.v1Modulus * (2 ^ S + 2 ^ (3 * S) + 2 ^ (5 * S) + 2 ^ (7 * S) + 1)
    let f : ℕ → ZMod Params.v1Modulus := fun j =>
      if h : j < 8 then (x ⟨j, h⟩ : ZMod Params.v1Modulus) else 0
    odd < bias ∧ even + odd < 2 ^ 121 ∧ even + bias - odd < 2 ^ 121 ∧
    ((residueWord (even + odd) : ℕ) : ZMod Params.v1Modulus) =
      projEval 7 f ((2 : ZMod Params.v1Modulus) ^ S, 1) ∧
    ((residueWord (even + bias - odd) : ℕ) : ZMod Params.v1Modulus) =
      projEval 7 f (-(2 : ZMod Params.v1Modulus) ^ S, 1)) ∧
  (∀ (c : ℕ → ZMod Params.v1Modulus) (pt : ZMod Params.v1Modulus × ZMod Params.v1Modulus),
    projEval 7 (fun j => c (7 - j)) (pt.2, pt.1) = projEval 7 c pt) ∧
  (∀ c : Fin 4 → ℕ, (∀ i, c i < 2 ^ 64) →
    let e1 := c 0 + c 2
    let o1 := c 1 + c 3
    let e2 := c 0 + c 2 * 4
    let o2 := (c 1 + c 3 * 4) * 2
    let r2 := (((c 0 * 2 + c 1) * 2 + c 2) * 2) + c 3
    let f : ℕ → ZMod Params.v1Modulus := fun j =>
      if h : j < 4 then (c ⟨j, h⟩ : ZMod Params.v1Modulus) else 0
    o1 < 3 * Params.v1Modulus ∧ e1 + o1 < 2 ^ 121 ∧ e1 + 3 * Params.v1Modulus - o1 < 2 ^ 121 ∧
    o2 < 11 * Params.v1Modulus ∧ e2 + o2 < 2 ^ 121 ∧ e2 + 11 * Params.v1Modulus - o2 < 2 ^ 121 ∧
    r2 < 2 ^ 121 ∧
    (c 0 : ZMod Params.v1Modulus) = projEval 3 f (toom4Pts 0) ∧
    (c 3 : ZMod Params.v1Modulus) = projEval 3 f (toom4Pts 1) ∧
    ((residueWord (e1 + o1) : ℕ) : ZMod Params.v1Modulus) = projEval 3 f (toom4Pts 2) ∧
    ((residueWord (e1 + 3 * Params.v1Modulus - o1) : ℕ) : ZMod Params.v1Modulus) =
      projEval 3 f (toom4Pts 3) ∧
    ((residueWord (e2 + o2) : ℕ) : ZMod Params.v1Modulus) = projEval 3 f (toom4Pts 4) ∧
    ((residueWord (e2 + 11 * Params.v1Modulus - o2) : ℕ) : ZMod Params.v1Modulus) =
      projEval 3 f (toom4Pts 5) ∧
    ((residueWord r2 : ℕ) : ZMod Params.v1Modulus) = projEval 3 f (toom4Pts 6)) ∧
  (∀ s : LazySched, s.products.length ≤ toom8MaxProducts →
    (∀ x ∈ s.products, x ≤ (2 ^ 64 - 1) * (2 ^ 64 - 1)) →
    s.U64Safe ∧ s.run = (s.products.sum % 2 ^ 128, s.products.sum / 2 ^ 128) ∧
    foldWide s.run.1 s.run.2 < Params.v1Modulus ∧
    ((foldWide s.run.1 s.run.2 : ℕ) : ZMod Params.v1Modulus) =
      (s.products.sum : ZMod Params.v1Modulus)) ∧
  (∀ s t : LazySched, s.products.Perm t.products → s.run = t.run) ∧
  (∀ (n : ℕ) (σ : ZMod Params.v1Modulus) (a b : Fin n → RqC Params.v1Modulus 64),
    ∃ sched, Toom8HalfAccum σ a b sched) ∧
  (∀ (a : RqC Params.v1Modulus 64) (h : Fin 2) (i : Fin 15) (p : Fin 7),
    preparePieces a h i p < 2 ^ 64 ∧
    (preparePieces a h i p : ZMod Params.v1Modulus) =
      toom8x4Eval toom8Pts toom4Pts (halveN 32 (halfRoot h) (zseq a)) i p) ∧
  ∀ n : ℕ, n ≤ toom8MaxProducts → ∀ (a b : Fin n → RqC Params.v1Modulus 64)
    (schedP schedN : Fin 15 → Fin 7 → LazySched),
    PreparedSchedule 0 a b schedP → PreparedSchedule 1 a b schedN → ∀ k : Fin 64,
    (∑ c, a c * b c).zcoeff k =
      crtJoin 32 (toZ crtHalf) (toZ crtHalfOverR)
        (foldBack 32 (toZ crtR) (toom8x4Interp toom8Pts toom4Pts fun i p =>
          ((foldWide (schedP i p).run.1 (schedP i p).run.2 : ℕ) : ZMod Params.v1Modulus)))
        (foldBack 32 (-toZ crtR) (toom8x4Interp toom8Pts toom4Pts fun i p =>
          ((foldWide (schedN i p).run.1 (schedN i p).run.2 : ℕ) : ZMod Params.v1Modulus))) k

open Toom8x4 in
theorem toom8x4CrtDot : Toom8x4CrtDot := by
  refine ⟨Params.v1Modulus_eq, rfl,
    fun v hv => ⟨(residueWord_lt hv).1, (residueWord_lt hv).2, residueWord_cast hv⟩,
    fun lo hi hlo hhi => ⟨tFold_lt_nine_Q hhi, (prepare_halves_bounds hlo hhi).1,
      (prepare_halves_bounds hlo hhi).2, prepare_h0_cast hlo hhi, prepare_h1_cast hlo hhi⟩,
    fun x hx => ?_, fun S hS x hx => ?_, fun c pt => projEval_rev 7 c pt, fun c hc => ?_,
    fun s hlen hxs => ⟨s.u64Safe hlen hxs, s.run_eq_divMod, (s.capacity_v1 hlen hxs).2.2.2.2.1,
      (s.capacity_v1 hlen hxs).2.2.2.2.2⟩,
    fun _ _ h => LazySched.run_eq_of_perm h, fun _ σ a b => Toom8HalfAccum.exists_sched σ a b,
    fun a h i p => ⟨preparePieces_lt a h i p, preparePieces_cast a h i p⟩,
    fun _ hn => toom8x4_prepare_crt_dot_eq_sum_mul_sched hn⟩
  · obtain ⟨h1, -, h2, -, h3⟩ := pairShift0_bounds x hx
    exact ⟨h1, h2, h3, pairShift0_cast x hx⟩
  · obtain ⟨h1, -, h2, -, h3⟩ := pairShift_bounds S hS x hx
    exact ⟨h1, h2, h3, pairShift_cast S hS x hx⟩
  · obtain ⟨h1, -, h2, -, h3, h4, -, h5, -, h6, -, h7⟩ := evalToom4_bounds c hc
    exact ⟨h1, h2, h3, h4, h5, h6, h7, evalToom4_cast c hc⟩

/-! ## Arithmetic on 64-bit words -/

/-- For v1's modulus `q = 2^64 − 59`, compiled code computes ring
products, and products, sums and differences in `E`, on 64-bit words (`Foundations.Ring.Rq.Native`). On
words, `mulmod` is the product modulo `q`, and on words below `q`, `addmod` and `submod` are the
sum and difference modulo `q`. The word-level ring and `E` operations are the definitions', and
compiled code runs them in place of the definitions (`@[csimp]`) only when the modulus is `q`. -/
def NativeArith : Prop :=
  Native.P = 2 ^ 64 - 59 ∧
  (∀ a b : UInt64, (Native.mulmod a b).toNat = a.toNat * b.toNat % (2 ^ 64 - 59)) ∧
  (∀ a b : UInt64, a.toNat < 2 ^ 64 - 59 → b.toNat < 2 ^ 64 - 59 →
    (Native.addmod a b).toNat = (a.toNat + b.toNat) % (2 ^ 64 - 59) ∧
    (Native.submod a b).toNat =
      (a.toNat + (2 ^ 64 - 59 - b.toNat)) % (2 ^ 64 - 59)) ∧
  (∀ (N : ℕ) (x y : RqC (2 ^ 64 - 59) N),
    RqC.mulNative (q := 2 ^ 64 - 59) rfl x y = x * y) ∧
  (∀ (r : ℕ) (x y : Fq2 (2 ^ 64 - 59) r),
    Fq2.mulNative (q := 2 ^ 64 - 59) rfl x y = x * y ∧
      Fq2.addNative (q := 2 ^ 64 - 59) rfl x y = x + y ∧
      Fq2.subNative (q := 2 ^ 64 - 59) rfl x y = x - y) ∧
  (∀ (q N : ℕ) [NeZero q] (x y : RqC q N),
    RqC.mulFast x y = if hq : q = Native.P then RqC.mulNative hq x y else x * y) ∧
  @RqC.mul = @RqC.mulFast ∧ @Fq2.mul = @Fq2.mulFast ∧ @Fq2.add = @Fq2.addFast ∧
    @Fq2.sub = @Fq2.subFast

theorem nativeArith : NativeArith :=
  ⟨rfl, Native.mulmod_toNat, fun a b ha hb => ⟨Native.addmod_toNat a b ha hb,
    Native.submod_toNat a b ha hb⟩, fun _ x y => RqC.mulNative_eq (q := 2 ^ 64 - 59) rfl x y,
    fun _ x y => ⟨Fq2.mulNative_eq (q := 2 ^ 64 - 59) rfl x y,
      Fq2.addNative_eq (q := 2 ^ 64 - 59) rfl x y,
      Fq2.subNative_eq (q := 2 ^ 64 - 59) rfl x y⟩,
    fun _ _ _ _ _ => rfl, RqC.mul_eq_mulFast, Fq2.mul_eq_mulFast, Fq2.add_eq_addFast,
    Fq2.sub_eq_subFast⟩

/-! ## The vector emitter -/

/-- The emitter's constants are v1's `q = 2^64 − 59` and `N = 64`. -/
def VectorParams : Prop :=
  Export.q = 2 ^ 64 - 59 ∧ Export.q = Params.v1.q ∧ Export.N = Params.v1.N

theorem vectorParams : VectorParams :=
  ⟨by rw [Export.params_eq_v1.1]; exact Params.v1Modulus_eq, Export.params_eq_v1⟩

-- Every theorem a vector file names exists.
open Lean Elab Command in
run_cmd do
  let env ← getEnv
  for n in Export.allTheorems do
    unless env.contains n.toName do
      throwError m!"vector files name {n}, which does not exist"

/-! ## Evaluation at v1 -/

/-- `X^i` in v1's ring. -/
def X (i : ℕ) : Export.R :=
  RqC.ofFn fun j => if j.val = i then 1 else 0

#guard X 1 ^ 128 == 1
#guard X 32 ^ 2 == -1
#guard X 63 * X 1 == -1
#guard X 63 * X 2 == -X 1
#guard X 40 * X 41 == -X 17
#guard X 3 * X 5 == X 8
#guard (X 1 + 1) * (X 1 - 1) == X 2 - 1
#guard RqC.infNorm (-(1 : Export.R)) == 1
#guard RqC.oneNorm (Export.const 5 - X 0) == 5 * 64 - 1
#guard RqC.infNorm (Export.const ((Export.q - 1) / 2)) == (Export.q - 1) / 2
#guard RqC.infNorm (Export.const ((Export.q + 1) / 2)) == (Export.q - 1) / 2
#guard RqC.digits 736 2 (Export.const (-541695)) ⟨1, by omega⟩ == Export.const (-735)
#guard RqC.decode (RqC.encode (Export.const (-1))) == some (Export.const (-1))
#guard (RqC.decode (Export.setWord (RqC.encode (X 0)) 3 Export.q) : Option Export.R) == none
#guard (RqC.decode (RqC.encode (X 0) ++ [0]) : Option Export.R) == none
#guard RqC.isChallenge (Export.const 2) && RqC.isChallenge (Export.const (-2))
#guard !RqC.isChallenge (Export.const 3) && !RqC.isChallenge (Export.const (-3))

-- Words at the edges: `(q − 1)^2 = 1`, the largest words, and wrap-around in `+` and `−`.
#guard (Native.mulmod (Native.P - 1).toUInt64 (Native.P - 1).toUInt64).toNat == 1
#guard (Native.mulmod 0xFFFFFFFFFFFFFFFF 0xFFFFFFFFFFFFFFFF).toNat == (2 ^ 64 - 1) ^ 2 % Native.P
#guard (Native.mulmod 0xFFFFFFFF00000000 0x00000000FFFFFFFF).toNat ==
  0xFFFFFFFF00000000 * 0x00000000FFFFFFFF % Native.P
#guard (Native.mulmod 0xFFFFFFFFFFFFFFFF 59).toNat == (2 ^ 64 - 1) * 59 % Native.P
#guard (Native.mulmod (Native.P - 1).toUInt64 0xFFFFFFFFFFFFFFFF).toNat ==
  (Native.P - 1) * (2 ^ 64 - 1) % Native.P
#guard (Native.addmod (Native.P - 1).toUInt64 1).toNat == 0
#guard (Native.addmod (Native.P - 1).toUInt64 (Native.P - 1).toUInt64).toNat == Native.P - 2
#guard (Native.submod 0 1).toNat == Native.P - 1
open Toom8x4 in
#guard residueWord (9 * Params.v1Modulus) == Params.v1Modulus &&
  preparePieces (-1) 1 0 1 == Params.v1Modulus
open Toom8x4 in
#guard foldWide (2 ^ 128 - 1) foldWideMaxHi ==
  (2 ^ 128 - 1 + 2 ^ 128 * foldWideMaxHi) % Params.v1Modulus
open Toom8x4 in
#guard residueWord (2 ^ 121 - 1) < 2 ^ 64 &&
  residueWord (2 ^ 121 - 1) % Params.v1Modulus == (2 ^ 121 - 1) % Params.v1Modulus
open Toom8x4 in
#guard let m := (2 ^ 64 - 1) * (2 ^ 64 - 1)
  (LazySched.merge (.add .zero m) (.addContiguous .zero [m, m])).run ==
    (2 * m + m - 2 * 2 ^ 128, 2)
open Toom8x4 in
#guard lazyAddPairContiguous (2 ^ 128 - 1, 0) (0, 0) [(2 ^ 64 - 1, 2 ^ 64 - 1, 1), (2, 3, 5)] ==
  (((2 ^ 64 - 1) * (2 ^ 64 - 1) + 5, 1), (2 ^ 64 + 9, 0))
-- The word-level ring product is `RqC.mulCoeff`'s product on `Fin q`.
#guard let a : Export.R := RqC.ofFn fun i => Fin.ofNat _ (Export.q - 1 - 7 * i.val)
  let b : Export.R := RqC.ofFn fun i => Fin.ofNat _ (2 ^ 63 + 11 * i.val)
  a * b == RqC.ofFn (RqC.mulCoeff a b)

/-! ## Axiom audit: targets, and every library theorem of `Foundations/Ring/Rq/`, `Proofs/Ring/Rq/` and `Proofs/Transcript/Encoding/` -/

#audit_axioms ProtogaLattice.Exec.Fq2.add128_carry_le_one
#audit_axioms ProtogaLattice.Exec.Fq2.add128_value
#audit_axioms ProtogaLattice.Exec.Fq2.fusedImag_eq
#audit_axioms ProtogaLattice.Exec.Fq2.fusedReal_eq
#audit_axioms ProtogaLattice.Exec.Fq2.product_lt_128
#audit_axioms ProtogaLattice.Exec.Fq2.reduceWide_eq
#audit_axioms ProtogaLattice.Exec.Fq2.reducedWords_eq
#audit_axioms ProtogaLattice.Exec.Prepared.interpolate_nodes_eq
#audit_axioms ProtogaLattice.Exec.colDigC_zero
#audit_axioms ProtogaLattice.Exec.rowValC_zero
#audit_axioms ProtogaLattice.Exec.scale_zero_witness
#audit_axioms ProtogaLattice.Exec.sumCube_zero_witness
#audit_axioms ProtogaLattice.Tests.ExecRq.rqCRing
#audit_axioms ProtogaLattice.Tests.ExecRq.rqCNorms
#audit_axioms ProtogaLattice.Tests.ExecRq.v1ChallengesC
#audit_axioms ProtogaLattice.Tests.ExecRq.rqCSignedDigits
#audit_axioms ProtogaLattice.Tests.ExecRq.rqCVecDigits
#audit_axioms ProtogaLattice.Tests.ExecRq.rqCCodec
#audit_axioms ProtogaLattice.Tests.ExecRq.rqCCommit
#audit_axioms ProtogaLattice.Tests.ExecRq.vectorParams
#audit_axioms ProtogaLattice.Tests.ExecRq.nativeArith
#audit_axioms ProtogaLattice.Tests.ExecRq.rqCCrtProduct
#audit_axioms ProtogaLattice.Tests.ExecRq.toom8x4CrtDot

-- Definitions: the ring instance, the isomorphism, the norm model, the challenge sets, the files
#audit_axioms ProtogaLattice.Exec.RqC.instCommRing
#audit_axioms ProtogaLattice.Exec.RqC.equivRq
#audit_axioms ProtogaLattice.Exec.rqcNorm
#audit_axioms ProtogaLattice.Exec.challengeSetC
#audit_axioms ProtogaLattice.Exec.v1ChallengeSet
#audit_axioms ProtogaLattice.Export.files
-- Foundations.Ring.Rq.Native
#audit_axioms ProtogaLattice.Exec.Native.expand
#audit_axioms ProtogaLattice.Exec.Native.limb_mul_le
#audit_axioms ProtogaLattice.Exec.Native.mulWide_spec
#audit_axioms ProtogaLattice.Exec.Native.eq_mod_of'
#audit_axioms ProtogaLattice.Exec.Native.carry
#audit_axioms ProtogaLattice.Exec.Native.mulmod_key
#audit_axioms ProtogaLattice.Exec.Native.toNat_carryBit
#audit_axioms ProtogaLattice.Exec.Native.mod_of_key
#audit_axioms ProtogaLattice.Exec.Native.canon_toNat
#audit_axioms ProtogaLattice.Exec.Native.toNat_add_carry
#audit_axioms ProtogaLattice.Exec.Native.mulmod_toNat
#audit_axioms ProtogaLattice.Exec.Native.carry'
#audit_axioms ProtogaLattice.Exec.Native.addmod_nat
#audit_axioms ProtogaLattice.Exec.Native.submod_nat
#audit_axioms ProtogaLattice.Exec.Native.addmod_toNat
#audit_axioms ProtogaLattice.Exec.Native.submod_toNat
#audit_axioms ProtogaLattice.Exec.Native.addmod_lt
#audit_axioms ProtogaLattice.Exec.Native.submod_lt
#audit_axioms ProtogaLattice.Exec.Native.mulmod_lt
#audit_axioms ProtogaLattice.Exec.Native.foldl_rel
#audit_axioms ProtogaLattice.Exec.Native.negaStepW_lt
#audit_axioms ProtogaLattice.Exec.Native.negaCoeffW_lt
-- Foundations.Ring.Rq.Basic
#audit_axioms ProtogaLattice.Exec.RqC.toNat_words
#audit_axioms ProtogaLattice.Exec.RqC.toNat_words_fin
#audit_axioms ProtogaLattice.Exec.RqC.addStep_rel
#audit_axioms ProtogaLattice.Exec.RqC.sub_rel
#audit_axioms ProtogaLattice.Exec.RqC.negaStep_rel
#audit_axioms ProtogaLattice.Exec.RqC.mulNative_eq
#audit_axioms ProtogaLattice.Exec.RqC.mul_eq_mulFast
-- Foundations.Ring.Rq.Ring
#audit_axioms ProtogaLattice.Exec.val_toZ
#audit_axioms ProtogaLattice.Exec.toZ_add
#audit_axioms ProtogaLattice.Exec.toZ_mul
#audit_axioms ProtogaLattice.Exec.toZ_neg
#audit_axioms ProtogaLattice.Exec.toZ_sub
#audit_axioms ProtogaLattice.Exec.toZ_ofZ
#audit_axioms ProtogaLattice.Exec.ofZ_toZ
#audit_axioms ProtogaLattice.Exec.toZ_injective
#audit_axioms ProtogaLattice.Exec.toZ_zero
#audit_axioms ProtogaLattice.Exec.toZ_one
#audit_axioms ProtogaLattice.Exec.toZ_ofNat
#audit_axioms ProtogaLattice.Exec.toZ_ofInt
#audit_axioms ProtogaLattice.Exec.toZ_sumFin
#audit_axioms ProtogaLattice.Exec.centre_eq_valMinAbs
#audit_axioms ProtogaLattice.Exec.sum_ite_add_eq
#audit_axioms ProtogaLattice.Exec.sum_mul_negaSign
#audit_axioms ProtogaLattice.Exec.foldl_add_eq_sum
#audit_axioms ProtogaLattice.Exec.RqC.coeff_ofFn
#audit_axioms ProtogaLattice.Exec.RqC.ofFn_coeff
#audit_axioms ProtogaLattice.Exec.RqC.ext_coeff
#audit_axioms ProtogaLattice.Exec.RqC.zcoeff_ofFn
#audit_axioms ProtogaLattice.Exec.RqC.zcoeff_add
#audit_axioms ProtogaLattice.Exec.RqC.zcoeff_neg
#audit_axioms ProtogaLattice.Exec.RqC.zcoeff_sub
#audit_axioms ProtogaLattice.Exec.RqC.zcoeff_injective
#audit_axioms ProtogaLattice.Exec.RqC.zcoeff_zero
#audit_axioms ProtogaLattice.Exec.RqC.zcoeff_one
#audit_axioms ProtogaLattice.Exec.RqC.zcoeff_nsmul
#audit_axioms ProtogaLattice.Exec.RqC.zcoeff_zsmul
#audit_axioms ProtogaLattice.Exec.RqC.zcoeff_natCast
#audit_axioms ProtogaLattice.Exec.RqC.zcoeff_intCast
#audit_axioms ProtogaLattice.Exec.RqC.negaStep_eq_add
#audit_axioms ProtogaLattice.Exec.RqC.mulCoeff_eq_sumFin
#audit_axioms ProtogaLattice.Exec.RqC.zcoeff_mul
#audit_axioms ProtogaLattice.Exec.RqC.zcoeff_npow
#audit_axioms ProtogaLattice.Exec.RqC.mul_def
#audit_axioms ProtogaLattice.Exec.RqC.cf_toRq
#audit_axioms ProtogaLattice.Exec.RqC.toRq_injective
#audit_axioms ProtogaLattice.Exec.RqC.toRq_eq_iff
#audit_axioms ProtogaLattice.Exec.RqC.toRq_zero
#audit_axioms ProtogaLattice.Exec.RqC.toRq_one
#audit_axioms ProtogaLattice.Exec.RqC.toRq_add
#audit_axioms ProtogaLattice.Exec.RqC.toRq_neg
#audit_axioms ProtogaLattice.Exec.RqC.toRq_sub
#audit_axioms ProtogaLattice.Exec.RqC.toRq_mul
#audit_axioms ProtogaLattice.Exec.RqC.toRq_nsmul
#audit_axioms ProtogaLattice.Exec.RqC.toRq_zsmul
#audit_axioms ProtogaLattice.Exec.RqC.toRq_npow
#audit_axioms ProtogaLattice.Exec.RqC.cf_algebraMap
#audit_axioms ProtogaLattice.Exec.RqC.toRq_natCast
#audit_axioms ProtogaLattice.Exec.RqC.toRq_intCast
#audit_axioms ProtogaLattice.Exec.RqC.toRq_ofRq
#audit_axioms ProtogaLattice.Exec.RqC.ofRq_toRq
#audit_axioms ProtogaLattice.Exec.RqC.equivRq_apply
#audit_axioms ProtogaLattice.Exec.RqC.equivRq_symm_apply
#audit_axioms ProtogaLattice.Exec.RqC.sum_eq
-- Foundations.Ring.Rq.Norm
#audit_axioms ProtogaLattice.Exec.foldl_max_eq_sup
#audit_axioms ProtogaLattice.Exec.RqC.infNorm_eq
#audit_axioms ProtogaLattice.Exec.RqC.oneNorm_eq
#audit_axioms ProtogaLattice.Exec.RqC.cabs_zcoeff_le_infNorm
#audit_axioms ProtogaLattice.Exec.RqC.isChallenge_iff
#audit_axioms ProtogaLattice.Exec.RqC.infNorm_eq_negaInfNorm
#audit_axioms ProtogaLattice.Exec.RqC.oneNorm_eq_negaOneNorm
#audit_axioms ProtogaLattice.Exec.RqC.isChallenge_iff_mem
#audit_axioms ProtogaLattice.Exec.rqcNorm_norm
#audit_axioms ProtogaLattice.Exec.rqcNorm_opNorm
#audit_axioms ProtogaLattice.Exec.mem_challengeSetC
#audit_axioms ProtogaLattice.Exec.challengeSetC_T
#audit_axioms ProtogaLattice.Exec.card_challengeSetC
#audit_axioms ProtogaLattice.Exec.mem_v1ChallengeSet
#audit_axioms ProtogaLattice.Exec.v1ChallengeSet_T
#audit_axioms ProtogaLattice.Exec.card_v1ChallengeSet
-- Foundations.Ring.Rq.Digits
#audit_axioms ProtogaLattice.Exec.sum_digits_eq_mod
#audit_axioms ProtogaLattice.Exec.sum_natDigit
#audit_axioms ProtogaLattice.Exec.sdigit_eq
#audit_axioms ProtogaLattice.Exec.sum_sdigit
#audit_axioms ProtogaLattice.Exec.natAbs_sdigit_le
#audit_axioms ProtogaLattice.Exec.balReach_succ
#audit_axioms ProtogaLattice.Exec.balReach_zero
#audit_axioms ProtogaLattice.Exec.balReach_nonneg
#audit_axioms ProtogaLattice.Exec.balDigit_zero
#audit_axioms ProtogaLattice.Exec.balDigit_succ
#audit_axioms ProtogaLattice.Exec.sum_balDigit
#audit_axioms ProtogaLattice.Exec.abs_balDigit_le
#audit_axioms ProtogaLattice.Exec.RqC.zcoeff_digits
#audit_axioms ProtogaLattice.Exec.RqC.infNorm_digits_le
#audit_axioms ProtogaLattice.Exec.RqC.cf_natCast_pow_mul
#audit_axioms ProtogaLattice.Exec.RqC.sum_digits
#audit_axioms ProtogaLattice.Exec.RqC.eq_zero_of_infNorm_eq_zero
#audit_axioms ProtogaLattice.Exec.RqC.sum_vecDigits
#audit_axioms ProtogaLattice.Exec.RqC.vecNorm_vecDigits_le
#audit_axioms ProtogaLattice.Exec.RqC.vecDigits_spec
-- Proofs.Transcript.Encoding.Spec
#audit_axioms ProtogaLattice.Exec.length_wordBytes
#audit_axioms ProtogaLattice.Exec.wordValue_cons
#audit_axioms ProtogaLattice.Exec.wordValue_wordBytes
#audit_axioms ProtogaLattice.Exec.wordValue_lt
#audit_axioms ProtogaLattice.Exec.wordBytes_wordValue
#audit_axioms ProtogaLattice.Exec.getElem?_wordBytes
#audit_axioms ProtogaLattice.Exec.getElem?_flatten_ofFn
#audit_axioms ProtogaLattice.Exec.length_flatten_ofFn
#audit_axioms ProtogaLattice.Exec.encodeFn_succ
#audit_axioms ProtogaLattice.Exec.consFn_eq
#audit_axioms ProtogaLattice.Exec.length_encodeFn
#audit_axioms ProtogaLattice.Exec.decodeFn_succ
#audit_axioms ProtogaLattice.Exec.decodeFn_succ_eq_some
#audit_axioms ProtogaLattice.Exec.decodeFn_eq_some
#audit_axioms ProtogaLattice.Exec.decodeFn_eq_some_exists
#audit_axioms ProtogaLattice.Exec.decodeFn_isSome_iff
#audit_axioms ProtogaLattice.Exec.getElem?_encodeFn
#audit_axioms ProtogaLattice.Exec.decodeCoeff_eq_some
#audit_axioms ProtogaLattice.Exec.length_of_decodeCoeff
#audit_axioms ProtogaLattice.Exec.decodeCoeff_isSome_iff
#audit_axioms ProtogaLattice.Exec.RqC.length_encode
#audit_axioms ProtogaLattice.Exec.RqC.getElem?_encode
#audit_axioms ProtogaLattice.Exec.RqC.decode_eq_some_iff
#audit_axioms ProtogaLattice.Exec.RqC.decode_encode
#audit_axioms ProtogaLattice.Exec.RqC.decode_isSome_iff
#audit_axioms ProtogaLattice.Exec.RqC.length_encodeVec
#audit_axioms ProtogaLattice.Exec.RqC.encodeVec_eq_flatten
#audit_axioms ProtogaLattice.Exec.RqC.decodeVec_eq_some_iff
#audit_axioms ProtogaLattice.Exec.RqC.decodeVec_encodeVec
-- Foundations.Ring.Rq.Ajtai
#audit_axioms ProtogaLattice.Exec.length_rowMajor
#audit_axioms ProtogaLattice.Exec.getElem?_rowMajor
#audit_axioms ProtogaLattice.Exec.RqC.ofRowMajor_rowMajor
#audit_axioms ProtogaLattice.Exec.RqC.commit_eq_mulVec
#audit_axioms ProtogaLattice.Exec.RqC.toRq_commit
-- Export.VectorsSpec
#audit_axioms ProtogaLattice.Export.params_eq_v1

-- Foundations.Ring.Rq.Crt
#audit_axioms ProtogaLattice.Exec.sum_range_two_mul
#audit_axioms ProtogaLattice.Exec.convN_eq_zero
#audit_axioms ProtogaLattice.Exec.negaSign_halves
#audit_axioms ProtogaLattice.Exec.negaN_halve
#audit_axioms ProtogaLattice.Exec.crtJoin_halve
#audit_axioms ProtogaLattice.Exec.halveN_sum
#audit_axioms ProtogaLattice.Exec.foldBack_sum
#audit_axioms ProtogaLattice.Exec.convN_kara
#audit_axioms ProtogaLattice.Exec.karaUp_leaves
#audit_axioms ProtogaLattice.Exec.karaJoin_sum
#audit_axioms ProtogaLattice.Exec.karaUp_sum
#audit_axioms ProtogaLattice.Exec.crt_kara_sum
#audit_axioms ProtogaLattice.Exec.zcoeff_mul_negaN
#audit_axioms ProtogaLattice.Exec.zcoeff_sum
#audit_axioms ProtogaLattice.Exec.crtR_mul_self
#audit_axioms ProtogaLattice.Exec.two_mul_crtHalf
#audit_axioms ProtogaLattice.Exec.two_mul_crtR_mul_crtHalfOverR
#audit_axioms ProtogaLattice.Exec.leafWords_lt
#audit_axioms ProtogaLattice.Exec.convNat_cast
#audit_axioms ProtogaLattice.Exec.slots_v1
#audit_axioms ProtogaLattice.Exec.crt_kara_v1
#audit_axioms ProtogaLattice.Exec.crt_kara_top_v1
#audit_axioms ProtogaLattice.Exec.convNat_le
#audit_axioms ProtogaLattice.Exec.slot_wraps_lt_v1
#audit_axioms ProtogaLattice.Exec.lazy_fst_lt
#audit_axioms ProtogaLattice.Exec.lazy_tile
-- Foundations.Ring.Rq.Toom8x4
#audit_axioms ProtogaLattice.Exec.Toom8x4.two_pow_64_cast_v1
#audit_axioms ProtogaLattice.Exec.Toom8x4.residueWord_lt
#audit_axioms ProtogaLattice.Exec.Toom8x4.residueWord_cast
#audit_axioms ProtogaLattice.Exec.Toom8x4.tFold_lt_nine_Q
#audit_axioms ProtogaLattice.Exec.Toom8x4.prepare_halves_bounds
#audit_axioms ProtogaLattice.Exec.Toom8x4.tFold_cast
#audit_axioms ProtogaLattice.Exec.Toom8x4.prepare_h0_cast
#audit_axioms ProtogaLattice.Exec.Toom8x4.prepare_h1_cast
#audit_axioms ProtogaLattice.Exec.Toom8x4.pairShift0_bounds
#audit_axioms ProtogaLattice.Exec.Toom8x4.pairShift_bounds
#audit_axioms ProtogaLattice.Exec.Toom8x4.evalToom4_bounds
#audit_axioms ProtogaLattice.Exec.Toom8x4.halfWord_lt
#audit_axioms ProtogaLattice.Exec.Toom8x4.pairShift_lt
#audit_axioms ProtogaLattice.Exec.Toom8x4.evalToom8_lt
#audit_axioms ProtogaLattice.Exec.Toom8x4.evalToom4_lt
#audit_axioms ProtogaLattice.Exec.Toom8x4.preparePieces_lt
#audit_axioms ProtogaLattice.Exec.Toom8x4.foldWide_exact
#audit_axioms ProtogaLattice.Exec.Toom8x4.toom8_acc_wraps_lt
#audit_axioms ProtogaLattice.Exec.Toom8x4.toom8_acc_capacity_v1
#audit_axioms ProtogaLattice.Exec.Toom8x4.toom8_nightstream_headroom
#audit_axioms ProtogaLattice.Exec.Toom8x4.lazyMerge_carry_le_one
#audit_axioms ProtogaLattice.Exec.Toom8x4.lazyMerge_fst_lt
#audit_axioms ProtogaLattice.Exec.Toom8x4.lazyMerge_sum
#audit_axioms ProtogaLattice.Exec.Toom8x4.lazy_eq_divMod
#audit_axioms ProtogaLattice.Exec.Toom8x4.lazy_foldl_eq_divMod
#audit_axioms ProtogaLattice.Exec.Toom8x4.lazyMerge_divMod
#audit_axioms ProtogaLattice.Exec.Toom8x4.lazyMerge_foldl
#audit_axioms ProtogaLattice.Exec.Toom8x4.lazyAddContiguous_eq_foldl
#audit_axioms ProtogaLattice.Exec.Toom8x4.lazy_pair_foldl
#audit_axioms ProtogaLattice.Exec.Toom8x4.lazyAddPairContiguous_eq
#audit_axioms ProtogaLattice.Exec.Toom8x4.lazyMerge_wraps_lt_of_lt
#audit_axioms ProtogaLattice.Exec.Toom8x4.lazyMerge_wraps_lt_of_sum
#audit_axioms ProtogaLattice.Exec.Toom8x4.LazySched.run_eq_foldl
#audit_axioms ProtogaLattice.Exec.Toom8x4.LazySched.run_eq_divMod
#audit_axioms ProtogaLattice.Exec.Toom8x4.LazySched.run_eq_of_perm
#audit_axioms ProtogaLattice.Exec.Toom8x4.LazySched.capacity_v1
#audit_axioms ProtogaLattice.Exec.Toom8x4.LazySched.run_snd_lt
#audit_axioms ProtogaLattice.Exec.Toom8x4.LazySched.u64Safe
-- Proofs.Ring.Rq.Toom8x4
#audit_axioms ProtogaLattice.Exec.Toom8x4.projEval_add
#audit_axioms ProtogaLattice.Exec.Toom8x4.projEval_sum
#audit_axioms ProtogaLattice.Exec.Toom8x4.projEval_conv
#audit_axioms ProtogaLattice.Exec.Toom8x4.lagrangeNumPoly_natDegree_le
#audit_axioms ProtogaLattice.Exec.Toom8x4.projEval_lagrangeNumPoly
#audit_axioms ProtogaLattice.Exec.Toom8x4.projEval_lagrangeNumPoly.coeff_X_mul_zero_or_pred
#audit_axioms ProtogaLattice.Exec.Toom8x4.projVandermonde_mul_lagrangeInv
#audit_axioms ProtogaLattice.Exec.Toom8x4.lagrangeInv_mul_projVandermonde
#audit_axioms ProtogaLattice.Exec.Toom8x4.projLagrange_recover
#audit_axioms ProtogaLattice.Exec.Toom8x4.toom8x4_conv32
#audit_axioms ProtogaLattice.Exec.Toom8x4.toom8Pts_det_ne_zero
#audit_axioms ProtogaLattice.Exec.Toom8x4.toom4Pts_det_ne_zero
#audit_axioms ProtogaLattice.Exec.Toom8x4.toom8x4_crt_dot_eq_sum_mul
#audit_axioms ProtogaLattice.Exec.Toom8x4.pairShift0_cast
#audit_axioms ProtogaLattice.Exec.Toom8x4.pairShift_cast
#audit_axioms ProtogaLattice.Exec.Toom8x4.projEval_rev
#audit_axioms ProtogaLattice.Exec.Toom8x4.evalToom4_cast
#audit_axioms ProtogaLattice.Exec.Toom8x4.halfWord_cast
#audit_axioms ProtogaLattice.Exec.Toom8x4.projEval_wordSeq
#audit_axioms ProtogaLattice.Exec.Toom8x4.projEval_rev_words
#audit_axioms ProtogaLattice.Exec.Toom8x4.evalToom8_cast
#audit_axioms ProtogaLattice.Exec.Toom8x4.evalToom4_word_cast
#audit_axioms ProtogaLattice.Exec.Toom8x4.preparePieces_cast
#audit_axioms ProtogaLattice.Exec.Toom8x4.toom8_sched_lane_cast
#audit_axioms ProtogaLattice.Exec.Toom8x4.Toom8HalfAccum.exists_sched
#audit_axioms ProtogaLattice.Exec.Toom8x4.Toom8HalfAccum.grid
#audit_axioms ProtogaLattice.Exec.Toom8x4.toom8x4_crt_dot_eq_sum_mul_sched
#audit_axioms ProtogaLattice.Exec.Toom8x4.preparePieces_halfAccum
#audit_axioms ProtogaLattice.Exec.Toom8x4.toom8x4_prepare_crt_dot_eq_sum_mul_sched


/-! ## Shared seed-derived key -/

/-- The shared row-major cache and its complete-batch fallback read the seed-derived key. -/
def SharedKeyRead : Prop :=
  ∀ (q N κ blocks : ℕ) [NeZero q] (seed sharedSeed : List UInt8)
    (sharedRows row : ℕ) (columns : List ℕ),
    sharedKeyBatch q N κ blocks seed sharedSeed sharedRows row columns =
      columns.map (keyElement q N seed row)

theorem sharedKeyRead : SharedKeyRead := by
  intro q N κ blocks _ seed sharedSeed sharedRows row columns
  exact sharedKeyBatch_eq q N κ blocks seed sharedSeed sharedRows row columns

#guard (sharedKeyElement 17 2 2 [1, 2, 3, 4, 5, 6, 7, 8] 1 0).coeff ⟨0, by decide⟩ == 5
#guard (sharedKeyElement 17 2 2 [1, 2, 3, 4, 5, 6, 7, 8] 1 0).coeff ⟨1, by decide⟩ == 6
#guard decide (sharedKeyBatch 17 1 2 2 [] [] 2 1 [0, 1] =
  [keyElement 17 1 [] 1 0, keyElement 17 1 [] 1 1])
#guard decide (sharedKeyBatch 17 1 2 2 [] [] 2 1 [0, 2] =
  [keyElement 17 1 [] 1 0, keyElement 17 1 [] 1 2])

#audit_axioms ProtogaLattice.Exec.pairedWriteOffset
#audit_axioms ProtogaLattice.Exec.sharedKeyWords_length
#audit_axioms ProtogaLattice.Exec.sharedKeyWords_get
#audit_axioms ProtogaLattice.Exec.pairedKeyWord_eq
#audit_axioms ProtogaLattice.Exec.sharedKeyWords_pair
#audit_axioms ProtogaLattice.Exec.sharedKeyElement_eq
#audit_axioms ProtogaLattice.Exec.sharedKeyBatch_eq
#audit_axioms ProtogaLattice.Tests.ExecRq.sharedKeyRead

/-! ## Fused extension multiplication and zero fresh claims -/

local instance : NeZero Native.P := ⟨by decide⟩

def FusedExtensionProduct : Prop :=
  ∀ x y : Fq2 Native.P 2, Fq2.mulFused x y = x * y

theorem fusedExtensionProduct : FusedExtensionProduct := Fq2.mulFused_eq

#guard Fq2.add128 (2 ^ 128 - 1) 1 == (0, 1)
#guard Fq2.fusedReal 3 4 5 6 == 63
#guard Fq2.fusedImag 3 4 5 6 == 38

#audit_axioms ProtogaLattice.Exec.Fq2.fused_carries_le_one
#audit_axioms ProtogaLattice.Exec.Fq2.mulFused_eq
#audit_axioms ProtogaLattice.Exec.laneValC_zero
#audit_axioms ProtogaLattice.Exec.laneVTab_zero
#audit_axioms ProtogaLattice.Tests.ExecRq.fusedExtensionProduct

#guard Fq2.foldedWord (2^128 - 1) == 3480
#guard (Fq2.reducedWords (2^128 - 1) 2).toNat == 10442
#audit_axioms ProtogaLattice.Exec.Fq2.foldedWord_eq
#audit_axioms ProtogaLattice.Exec.Fq2.reducedWords_agrees


/-- The masked dot product from the prepared 63-point evaluation tables gives each coefficient
of the executable Ajtai commitment. -/
def PreparedMaskedCommit : Prop :=
  ∀ (κ n : ℕ) (A : Matrix (Fin κ) (Fin n) (RqC Params.v1Modulus 64))
    (w r : Fin n → RqC Params.v1Modulus 64) (i : Fin κ) (k : Fin 64),
    Prepared.row (A i) (fun j => w j + r j) k - Prepared.row (A i) r k = (RqC.commit A w i).zcoeff k

theorem preparedMaskedCommit : PreparedMaskedCommit := fun _ _ => Prepared.masked_commit

#audit_axioms ProtogaLattice.Exec.Prepared.node_inj
#audit_axioms ProtogaLattice.Exec.Prepared.node_word
#audit_axioms ProtogaLattice.Exec.Prepared.product_coeff
#audit_axioms ProtogaLattice.Exec.Prepared.interpolateSlot_eq
#audit_axioms ProtogaLattice.Exec.Prepared.dot_eq
#audit_axioms ProtogaLattice.Exec.Prepared.masked_row
#audit_axioms ProtogaLattice.Exec.Prepared.vanishing_zero
#audit_axioms ProtogaLattice.Exec.Prepared.vanishing_step
#audit_axioms ProtogaLattice.Exec.Prepared.vanishing_step_zero
#audit_axioms ProtogaLattice.Exec.Prepared.vanishing_step_succ
#audit_axioms ProtogaLattice.Exec.Prepared.vanishing_full
#audit_axioms ProtogaLattice.Exec.Prepared.nodalCoeff_eq
#audit_axioms ProtogaLattice.Exec.Prepared.descending_eq
#audit_axioms ProtogaLattice.Exec.Prepared.denominator_ne
#audit_axioms ProtogaLattice.Exec.Prepared.denominator_inv
#audit_axioms ProtogaLattice.Exec.Prepared.generated_weight
#audit_axioms ProtogaLattice.Exec.Prepared.wordDot_eq
#audit_axioms ProtogaLattice.Exec.Prepared.append_carry
#audit_axioms ProtogaLattice.Exec.Prepared.wordDot_bounds
#audit_axioms ProtogaLattice.Exec.Prepared.sum_pairs
#audit_axioms ProtogaLattice.Exec.Prepared.eval_signed
#audit_axioms ProtogaLattice.Exec.Prepared.power_eq
#audit_axioms ProtogaLattice.Exec.Prepared.sample_eq
#audit_axioms ProtogaLattice.Exec.Prepared.slot_eq
#audit_axioms ProtogaLattice.Exec.Prepared.row_eq
#audit_axioms ProtogaLattice.Exec.Prepared.masked_commit
#audit_axioms ProtogaLattice.Exec.Prepared.masked_prefix
#audit_axioms ProtogaLattice.Tests.ExecRq.preparedMaskedCommit

end ProtogaLattice.Tests.ExecRq

#guard (ProtogaLattice.Exec.Fq2.mergedWords 0 0).toNat == 0
#guard (ProtogaLattice.Exec.Fq2.mergedWords (2^128 - 1) 2).toNat == 10442
#guard (ProtogaLattice.Exec.Fq2.mergedWords (2^128 - 1) (2^52)).toNat ==
  ((2^128 - 1) + 2^52 * 2^128) % ProtogaLattice.Exec.Native.P
#audit_axioms ProtogaLattice.Exec.Fq2.merged_bounds
#audit_axioms ProtogaLattice.Exec.Fq2.merged_corrected_mod
#audit_axioms ProtogaLattice.Exec.Fq2.mergedT_mod
#audit_axioms ProtogaLattice.Exec.Fq2.merged_mul_word
#audit_axioms ProtogaLattice.Exec.Fq2.merged_carry
#audit_axioms ProtogaLattice.Exec.Fq2.mergedWide_eq
#audit_axioms ProtogaLattice.Exec.Fq2.mergedWords_eq
