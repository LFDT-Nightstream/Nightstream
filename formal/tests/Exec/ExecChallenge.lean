import ProtogaLattice
import tests.Meta.AxiomAudit

/-!
# DR-023's challenge decoder: known answers and its law

DR-023 (`paper/decisions/DR-023-challenge-decoder.md`) makes SuperNeo's decoder of a challenge
of `C = [−2, 2]^N` from five field elements, `challengeOfDraw`, v1's: the transcript's sampler
reads it (`sampleChallenge`) and `F'` checks it (`Implementation.Circuits.Gadgets.Sampler`). Each `def … : Prop`
states one claim and the `theorem` after it proves it from the library (`Proofs.Transcript.Encoding.Spec`,
`Proofs.Transcript.Encoding.Law`).

* `DrawInC`: the challenge of five canonical elements lies in `C`, and its coefficient `h` is
  digit `h` of `(Σ_k x_k q^k) mod 5^N` in base 5, minus 2.
* `V1DrawLaw`: at v1 (`q = 2^64 − 59`, `N = 64`) the challenge of a digit vector `d` has
  `⌊q^5/5^64⌋` draws, one more when `d`'s index `Σ_h d_h 5^h` is below `q^5 mod 5^64`, and the
  challenge of index `0` has the one more. A test with values in `[0, 1]` has means over the draws
  and over `C` within `2^{−173}`. A set `B` is drawn with probability at most
  `(1 + 2^{−171}) |B| / 5^64`.

`#guard` decodes four draws over v1's ring: all zeros, all `q − 1`, the draw `(0, 1, 0, 0, 0)`,
whose integer is `q`, so its digits fix the order of the lanes, and a random draw. The expected
coefficients come from a Python transcription of DR-023's definition, not from Lean.
-/

namespace ProtogaLattice.Tests.ExecChallenge

open Finset ProtogaLattice.Math ProtogaLattice.Params ProtogaLattice.Exec

/-- The challenge of five canonical elements lies in `C = [−2, 2]^N`, and its coefficient `h` is
digit `h` of `(Σ_k x_k q^k) mod 5^N` in base 5, minus 2. -/
def DrawInC : Prop :=
  ∀ (q N : ℕ) [NeZero q] [NeZero N] [Fact (1 < q)], 5 ≤ q → ∀ xs : Fin 5 → Fin q,
    RqC.toRq (challengeOfDraw (N := N) xs) ∈ negaChallenges q N 2 ∧
      ∀ h : Fin N, (RqC.zcoeff (challengeOfDraw xs) h).valMinAbs =
        (((∑ k, (xs k).val * q ^ k.val) % 5 ^ N / 5 ^ h.val % 5 : ℕ) : ℤ) - 2

theorem drawInC : DrawInC := fun _ _ _ _ _ hq xs =>
  ⟨toRq_challengeOfDraw_mem hq xs, valMinAbs_challengeOfDraw hq xs⟩

/-- At v1, the challenge of the digit vector `d` has `⌊q^5/5^64⌋` draws, one more when `d`'s index
`Σ_h d_h 5^h` is below `q^5 mod 5^64`, and the challenge of index `0`, whose coefficients are all
`−2`, has the one more. A test with values in `[0, 1]` has means over the draws and over `C`
within `2^{−173}`. A set `B` is drawn with probability at most `(1 + 2^{−171}) |B| / 5^64`. -/
def V1DrawLaw : Prop :=
  (∀ d : Fin 64 → Fin 5,
    Nat.card {x : Fin 5 → Fin v1Modulus // RqC.toRq (challengeOfDraw x) = challengeOfDigits d} =
      v1Modulus ^ 5 / 5 ^ 64 +
        if (finFunctionFinEquiv d : ℕ) < v1Modulus ^ 5 % 5 ^ 64 then 1 else 0) ∧
  Nat.card {x : Fin 5 → Fin v1Modulus //
      RqC.toRq (challengeOfDraw x) = challengeOfDigits (N := 64) 0} = v1Modulus ^ 5 / 5 ^ 64 + 1 ∧
  (∀ f : NegaQ v1Modulus 64 → ℝ, (∀ c, 0 ≤ f c) → (∀ c, f c ≤ 1) →
    |(∑ x : Fin 5 → Fin v1Modulus, f (RqC.toRq (challengeOfDraw x))) / (v1Modulus : ℝ) ^ 5 -
        (∑ c ∈ negaChallenges v1Modulus 64 2, f c) / (5 : ℝ) ^ 64| < 1 / 2 ^ 173) ∧
  ∀ B : Finset (NegaQ v1Modulus 64),
    (Nat.card {x : Fin 5 → Fin v1Modulus // RqC.toRq (challengeOfDraw x) ∈ B} : ℝ) /
        (v1Modulus : ℝ) ^ 5 ≤ (1 + 1 / 2 ^ 171) * #B / 5 ^ 64

attribute [local irreducible] Real.instLT in
theorem v1DrawLaw : V1DrawLaw := by
  have hq : 5 ≤ v1Modulus := by norm_num [v1Modulus]
  refine ⟨fun d => card_fiber_challengeOfDraw hq d, ?_, fun f h0 h1 =>
    (abs_mean_challengeOfDraw_sub_le hq f h0 h1).trans_lt v1_drawDistance_lt,
    v1_prob_challengeOfDraw_mem_le⟩
  have index : (finFunctionFinEquiv (0 : Fin 64 → Fin 5) : ℕ) = 0 := by
    simp only [finFunctionFinEquiv_apply, Pi.zero_apply, Fin.val_zero, zero_mul, sum_const_zero]
  rw [card_fiber_challengeOfDraw hq, index]
  decide

/-! ## Known answers at v1 -/

/-- The centred coefficients of the challenge of a draw over v1's ring. -/
def coeffsOfDraw (xs : Fin 5 → Fin v1Modulus) : List Int :=
  List.ofFn fun h => centre ((challengeOfDraw (N := 64) xs).coeff h)

#guard coeffsOfDraw 0 == List.replicate 64 (-2)

#guard coeffsOfDraw (fun _ => -1) ==
  [-1, -1, 0, -1, 2, 1, 2, 0, 2, 2, -2, 1, -2, 1, -1, -1, -2, 2, -1, -1, -2, 2, -2, 2, -2, 0, 0, 2,
    1, -1, -2, 1, 1, 0, 0, 0, 2, 1, 2, 2, 0, 2, -1, 2, -2, 1, 2, 1, -1, 1, 2, 2, 0, -2, 1, 2, -2, 1,
    -2, 0, -1, 1, -1, -1]

#guard coeffsOfDraw ![0, 1, 0, 0, 0] ==
  [0, -1, 0, 0, 0, -1, -1, 0, -1, 2, 0, 2, -2, -2, 2, 2, -1, -1, 1, -2, 1, -2, 0, 0, 2, -1, 0, 0, -2,
    -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2,
    -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2]

#guard coeffsOfDraw ![336588732259638391, 2409587501154181921, 16954246813973755810,
    16818811485394256990, 8447433126257792666] ==
  [2, 0, 0, 2, 1, -1, -1, 1, -1, -1, 1, -1, -1, 2, -1, -1, -2, 2, -1, -2, 2, 1, -1, 1, -1, -2, -2,
    -2, 0, 1, -2, -2, -2, 2, -2, 1, 0, 2, -2, 1, 1, 0, -2, 2, -1, 0, -1, -1, 0, -1, -1, 1, -2, -1,
    1, 1, 0, -1, 1, 1, -2, 2, -2, 1]

#audit_axioms ProtogaLattice.Tests.ExecChallenge.drawInC
#audit_axioms ProtogaLattice.Tests.ExecChallenge.v1DrawLaw

#audit_axioms ProtogaLattice.Exec.zcoeff_challengeOfDraw
#audit_axioms ProtogaLattice.Exec.valMinAbs_challengeOfDraw
#audit_axioms ProtogaLattice.Exec.isChallenge_challengeOfDraw
#audit_axioms ProtogaLattice.Exec.toRq_challengeOfDraw_mem
#audit_axioms ProtogaLattice.Exec.intCast_digit_sub_two_eq_iff
#audit_axioms ProtogaLattice.Exec.challengeOfDigits_mem
#audit_axioms ProtogaLattice.Exec.challengeOfDigits_injective
#audit_axioms ProtogaLattice.Exec.toRq_challengeOfDraw_eq_iff
#audit_axioms ProtogaLattice.Exec.toRq_challengeOfDraw
#audit_axioms ProtogaLattice.Exec.card_fiber_challengeOfDraw
#audit_axioms ProtogaLattice.Exec.card_fiber_challengeOfDraw_le
#audit_axioms ProtogaLattice.Exec.card_challengeOfDraw_mem_le
#audit_axioms ProtogaLattice.Exec.abs_weighted_mean_sub_le
#audit_axioms ProtogaLattice.Exec.abs_mean_challengeOfDraw_sub_le
#audit_axioms ProtogaLattice.Exec.v1_drawDistance_lt
#audit_axioms ProtogaLattice.Exec.v1_prob_challengeOfDraw_mem_le

end ProtogaLattice.Tests.ExecChallenge
