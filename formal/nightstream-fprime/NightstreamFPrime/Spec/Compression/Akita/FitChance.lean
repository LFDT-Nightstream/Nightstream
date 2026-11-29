import NightstreamFPrime.Spec.Compression.Akita.ResponseTail
import NightstreamFPrime.Spec.Compression.Akita.Common
import NightstreamFPrime.Spec.Compression.Akita.Extract.Nonce

/-! The probability that the response of an honest fold of Akita does not fit, on the coefficient
route (ePrint 2026/1983, revision of 2026-11-23, Definition 10.5, Definition 10.6 with (149),
Lemma 10.7 and Corollary K.10 with (313)), with the numbers of the schedule file
`crates/ns-compress/artifacts/key20.aks`.

- `tail_le_pow`: for `71·k ≤ 100·ℓ` and `2·V·ℓ ≤ T²`, the bound `2N·exp(−T²/(2V))` of Akita
  (303) is at most `2N/2^k`.
- `response_unfit_le`: for decoders with `SignFair` and source blocks with `‖s_i‖_∞ ≤ β`, the
  response `z = Σ_i ι(c_i)·s_i` of a uniform view does not satisfy `Enc` with probability at most
  `2·N_A/2^k`, for `N_A = M·δ_com·d_A` coefficients. This is `q^rsp` of Akita (149) for one
  response, for each source with this bound.

The bound does not hold at the other levels by this proof. At level 2 of `key20.aks` the limit
of `Enc` is below the limit of Akita (313), and the levels 3 to 5 and the terminal have the
Euclidean route with a filter: there the bound is the premise (340) of Akita Appendix K.3. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita

open scoped BigOperators
open NightstreamFPrime.Spec.RandomOracle (mass mass_mono)
open NightstreamFPrime.Spec.Compression.Akita.Extract (view responseTries mass_tries_le)

attribute [local instance low] Classical.propDecidable

/-- The bound of Akita (303) with the rule `ln 2 ≤ 71/100` of the Akita code
(`crates/akita-params/src/sis/fold_linf_cap.rs`). -/
theorem tail_le_pow {N k ℓ T V : ℕ} (enough : 71 * k ≤ 100 * ℓ) (positive : 0 < V)
    (sized : 2 * V * ℓ ≤ T ^ 2) :
    2 * (N : ℝ) * Real.exp (-((T : ℝ) ^ 2) / (2 * V)) ≤ 2 * N / 2 ^ k := by
  have real : (0 : ℝ) < 2 * V := by exact_mod_cast Nat.mul_pos (by decide) positive
  have below : (ℓ : ℝ) ≤ (T : ℝ) ^ 2 / (2 * V) := by
    rw [le_div_iff₀ real]
    have cast : ((2 * V * ℓ : ℕ) : ℝ) ≤ ((T ^ 2 : ℕ) : ℝ) := Nat.cast_le.mpr sized
    push_cast at cast
    linarith
  have small : Real.exp (-((T : ℝ) ^ 2) / (2 * V)) ≤ 1 / 2 ^ k := by
    rw [neg_div, Real.exp_neg, one_div]
    exact inv_anti₀ (by positivity)
      ((two_pow_le_exp enough).trans (Real.exp_le_exp.mpr below))
  calc 2 * (N : ℝ) * Real.exp (-((T : ℝ) ^ 2) / (2 * V)) ≤ 2 * N * (1 / 2 ^ k) :=
        mul_le_mul_of_nonneg_left small (by positivity)
    _ = 2 * N / 2 ^ k := by ring

theorem mass_or_le {Ω : Type} [Fintype Ω] (A B : Set Ω) :
    mass {ω | ω ∈ A ∨ ω ∈ B} ≤ mass A + mass B := by
  unfold mass
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun ω _ => ?_
  by_cases a : ω ∈ A <;> by_cases b : ω ∈ B <;> simp [a, b]

theorem mass_empty_le {Ω : Type} [Fintype Ω] {A : Set Ω} (empty : ∀ ω, ω ∉ A) : mass A ≤ 0 := by
  unfold mass
  refine le_of_eq (Finset.expect_eq_zero fun ω _ => ?_)
  simp [empty ω]

section Response

variable {S : Shape} (O : OpeningShape S) {Slot Coord : Type} [Fintype Slot] [Nonempty Slot]
  [Fintype Coord] [DecidableEq Coord]

/-- Akita (149) for one response on the coefficient route, by Lemma K.3 and (313): the response
`z = Σ_i ι(c_i)·s_i` of the fold challenges of a uniform view does not satisfy `Enc` with
probability at most `2·N_A/2^k`. `fair`: each decoder has `SignFair`. `sparse`: each fold
challenge has `‖c‖_2² ≤ κ` (`normSq_of_mem` for a sparse family). `bounded`: `‖s_i‖_∞ ≤ β`.
`enough` and `sized`: `k·ln 2 ≤ ℓ ≤ T²/(2·B·κ·β²)` for the limit `T` of `Enc`. -/
theorem response_unfit_le (block : Fin S.blocks → Coord) (injective : Function.Injective block)
    (decode : Fin S.blocks → Slot → Option (Rq O.carrierDegree))
    (fair : ∀ i, SignFair (decode i)) {κ β b δ k ℓ : ℕ}
    (sparse : ∀ i slot c, decode i slot = some c → normSq c ≤ κ)
    (source : Fin S.blocks → S.Source) (bounded : ∀ i col, normInf (source i col) ≤ β)
    (two : 2 ≤ b) (enough : 71 * k ≤ 100 * ℓ) (positive : 0 < S.blocks * κ * β ^ 2)
    (sized : 2 * (S.blocks * κ * β ^ 2) * ℓ ≤ ((b / 2 - 1) * ∑ u ∈ Finset.range δ, b ^ u) ^ 2) :
    mass {look : Coord → Slot | ¬ Encodable b δ
      (response O (fun i => (decode i (look (block i))).getD 0) source)} ≤
      2 * (S.blockLength * S.sourceDigits * S.innerDegree : ℕ) / 2 ^ k := by
  have tail := decoded_tail (T := (b / 2 - 1) * ∑ u ∈ Finset.range δ, b ^ u) block injective
    decode fair sparse (embed O.stride O.stride_tower)
    (shifts_embed O.stride_tower) source bounded positive
  refine (mass_mono fun look unfit => ?_).trans (tail.trans ?_)
  · by_contra small
    refine unfit (encodable_of_magnitude two fun col j below => ?_)
    by_contra large
    exact small ⟨col, j, below, Nat.lt_of_not_le large⟩
  · have bound := tail_le_pow (N := S.blockLength * S.sourceDigits * S.innerDegree)
      enough positive sized
    have count : Fintype.card (Fin S.blockLength × Fin S.sourceDigits) * S.innerDegree =
        S.blockLength * S.sourceDigits * S.innerDegree := by
      rw [Fintype.card_prod, Fintype.card_fin, Fintype.card_fin]
    have cast : (2 : ℝ) * ((Fintype.card (Fin S.blockLength × Fin S.sourceDigits) : ℝ) *
        (S.innerDegree : ℝ)) = 2 * ((S.blockLength * S.sourceDigits * S.innerDegree : ℕ) : ℝ) := by
      rw [← count]
      push_cast
      ring
    rw [cast]
    push_cast at bound ⊢
    exact bound

end Response

end NightstreamFPrime.Spec.Compression.Akita
