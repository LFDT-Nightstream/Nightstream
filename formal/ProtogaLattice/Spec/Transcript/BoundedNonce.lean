import ProtogaLattice.Foundations.Norms.BoxMoments
import ProtogaLattice.Foundations.Norms.WholeWitnessL2
import ProtogaLattice.Implementation.Circuits.Gadgets.SpectralQ15
import ProtogaLattice.Proofs.Transcript.Encoding.Law

/-!
# Accepted quinary challenges and bounded nonce tables
-/

namespace ProtogaLattice.Exec

open Finset Nat ProtogaLattice.Math Circuit

local notation "Q" => Params.v1Modulus

noncomputable section

/-- The digit vectors whose centered coefficients pass the integer Q15 check at threshold `T`. -/
def boxQ15Accept (T : ℕ) : Finset (Fin 64 → Fin 5) :=
  univ.filter fun d => ∀ k : Fin 32, eval32SqQ15 (boxCoeffs d) k ≤ (q15ThresholdSq T : ℤ)

theorem mem_boxQ15Accept {T : ℕ} {d : Fin 64 → Fin 5} :
    d ∈ boxQ15Accept T ↔ ∀ k : Fin 32, eval32SqQ15 (boxCoeffs d) k ≤ (q15ThresholdSq T : ℤ) := by
  simp only [boxQ15Accept, mem_filter, mem_univ, true_and]

attribute [irreducible] boxQ15Accept

theorem boxQ15Accept_subset_spectral {T : ℕ} (hT : 1 ≤ T) :
    boxQ15Accept T ⊆ boxSpectralAccept (T : ℝ) := fun d hd =>
  mem_boxSpectralAccept.mpr fun k =>
    q15_threshold_certified T hT (boxCoeffs d) (boxCoeffs_abs_le d) (mem_boxQ15Accept.mp hd) k

open Classical in
/-- The `[-2, 2]^64` challenges passing the integer Q15 spectral check at threshold `T`, with exact
Euclidean operator norm at most `T` and unit differences. -/
def boxQ15ChallengeSet (T : ℕ) (hT : 1 ≤ T) : ChallengeSet exactL2NormModel where
  C := (boxQ15Accept T).image (challengeOfDigits (q := Q))
  T := T
  opNorm_le := by
    intro c hc
    obtain ⟨d, hd, rfl⟩ := mem_image.mp hc
    exact exactL2OpNorm_le_of_spectral (boxCoeffs d) T
      (mem_boxSpectralAccept.mp (boxQ15Accept_subset_spectral hT hd))
  isUnit_sub := by
    intro c hc c' hc' hne
    obtain ⟨d, _, rfl⟩ := mem_image.mp hc
    obtain ⟨d', _, rfl⟩ := mem_image.mp hc'
    exact box2_difference_isUnit (boxCoeffs d) (boxCoeffs d') (boxCoeffs_abs_le d)
      (boxCoeffs_abs_le d') fun h => hne (congrArg (negaOfIntCoeffs (q := Q)) h)

/-- The number of tables of `M` five-word draws, one for each nonce, none of which decodes into
`C`. -/
def nonceMissCount (C : Finset (NegaQ Q 64)) (M : ℕ) : ℕ :=
  Nat.card {F : Fin M → Fin 5 → Fin Q // ∀ n, RqC.toRq (challengeOfDraw (F n)) ∉ C}

/-- The number of tables of `M` five-word draws, one for each nonce, some of which decodes into
`B`. -/
def nonceHitCount (B : Finset (NegaQ Q 64)) (M : ℕ) : ℕ :=
  Nat.card {F : Fin M → Fin 5 → Fin Q // ∃ n, RqC.toRq (challengeOfDraw (F n)) ∈ B}

open Classical in
/-- The five-word draws that decode into `B`. -/
def badDraws (B : Finset (NegaQ Q 64)) : Finset (Fin 5 → Fin Q) :=
  univ.filter fun x => RqC.toRq (challengeOfDraw x) ∈ B

/-- The base-5 digits of `Σ_k x_k q^k mod 5^64`, which the draw `x` decodes to. -/
def drawDigits (x : Fin 5 → Fin Q) : Fin 64 → Fin 5 :=
  finFunctionFinEquiv.symm
    ⟨(finFunctionFinEquiv x : ℕ) % 5 ^ 64, Nat.mod_lt _ (pow_pos (by decide) 64)⟩

end

end ProtogaLattice.Exec
