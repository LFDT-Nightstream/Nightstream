import ProtogaLattice.Foundations.Commitments.ConstantColumnSIS
import ProtogaLattice.Spec.Parameters.ModuleSISGame
import ProtogaLattice.Proofs.Security.ModuleSIS.Seeded.Coverage

/-!
# Coefficient form of a v1 Module-SIS report

Paper 2, Definition 10.1 in Anthropic’s formal-math (487d5598, PaperDefs/P02.lean)
gives the coefficient relation. Theorem 10.2 uses uniform matrices. This implication
retains the matrix derived from the DR-011 seed.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.ModuleSISCoefficients

open Math Relations
open scoped Matrix

local notation "Q" => Params.v1Modulus

noncomputable def lift (v : SeededKernelCoverage.Vector) (i : Fin (2^19)) (j : Fin 64) : ℤ :=
  (Nega.cf (ZMod Q) 64 (RqC.toRq (v i)) j).valMinAbs

noncomputable abbrev polynomial (x : Fin 64 → ZMod Q) : NegaQ Q 64 :=
  Fintype.linearCombination (ZMod Q) (fun j : Fin 64 => Nega.θ (ZMod Q) 64 ^ (j : ℕ)) x

theorem strict_kernel (A : Matrix (Fin 17) (Fin (2^19)) (NegaQ Q 64)) (v : Fin (2^19) → NegaQ Q 64) :
    IsMSISSolution (negaNorm Q 64) A Params.v1.chainMSIS v ↔
      v ≠ 0 ∧ A *ᵥ v = 0 ∧ ∀ i j, (Nega.cf (ZMod Q) 64 (v i) j).valMinAbs.natAbs < 2^24 + 1 := by
  simp only [IsMSISSolution, NormModel.vecNorm_le_iff, negaNorm_norm, negaInfNorm_le_iff, Nat.lt_succ_iff]
  rfl

theorem reconstruct (x : NegaQ Q 64) : polynomial (Nega.cf (ZMod Q) 64 x) = x := by
  rw [polynomial,Fintype.linearCombination_apply,← Nega.cf_symm_apply,LinearEquiv.symm_apply_apply]

theorem roundtrip (v : SeededKernelCoverage.Vector) (i : Fin (2^19)) :
    polynomial (fun j => (lift v i j : ZMod Q)) = RqC.toRq (v i) := by
  simp only [lift,ZMod.coe_valMinAbs,reconstruct]

noncomputable def matrix (seed : List UInt8) (i : Fin (2^19)) (k : Fin 17) : Fin 64 → ZMod Q :=
  Nega.cf (ZMod Q) 64 (RqC.toRq (deriveKey Q 64 17 (2^19) seed k i))

theorem squared (v : SeededKernelCoverage.Vector) (β : ℕ)
    (short : (negaNorm Q 64).vecNorm (fun j => RqC.toRq (v j)) ≤ β) :
    ∑ i, ∑ j, (lift v i j).natAbs^2 ≤ 2^19 * 64 * β^2 := by
  have point (i : Fin (2^19)) (j : Fin 64) : (lift v i j).natAbs ≤ β :=
    (cabs_le_negaInfNorm (RqC.toRq (v i)) j).trans ((negaNorm Q 64).vecNorm_le_iff.mp short i)
  calc
    _ ≤ ∑ _i : Fin (2^19), ∑ _j : Fin 64, β^2 :=
      Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => Nat.pow_le_pow_left (point i j) 2
    _ = _ := by simp; ring

attribute [local irreducible] deriveKey lift

theorem squared_v1 (v : SeededKernelCoverage.Vector)
    (short : (negaNorm Q 64).vecNorm (fun j => RqC.toRq (v j)) ≤ Params.v1.chainMSIS) :
    (∑ i, ∑ j, lift v i j ^ 2 : ℤ) ≤ 2^73 := by
  have h : (∑ i, ∑ j, (lift v i j).natAbs^2 : ℕ) ≤ 2^73 :=
    (squared v _ short).trans (by decide)
  have cast : ((∑ i, ∑ j, (lift v i j).natAbs^2 : ℕ) : ℤ) ≤ 2^73 := by exact_mod_cast h
  simpa only [Nat.cast_sum,Nat.cast_pow,Int.natCast_natAbs,sq_abs] using cast

theorem v1 (seed : List UInt8) (v : SeededKernelCoverage.Vector) (wins : SeededKernelCoverage.valid seed v) :
    lift v ≠ 0 ∧
    (∀ k, ∑ i, polynomial (fun j => (lift v i j : ZMod Q)) * polynomial (matrix seed i k) = 0) ∧
    (∑ i, ∑ j, lift v i j ^ 2 : ℤ) ≤ 2^73 := by
  obtain ⟨nz,ker,norm⟩ := wins
  refine ⟨?_,?_,?_⟩
  · intro z
    apply nz
    funext i
    rw [← roundtrip v i,z]
    exact map_zero _
  · intro k
    simp only [matrix,reconstruct,roundtrip]
    calc
      _ = ∑ i, RqC.toRq (deriveKey Q 64 17 (2^19) seed k i) * RqC.toRq (v i) :=
        Finset.sum_congr rfl fun i _ => mul_comm _ _
      _ = 0 := congrFun ker k
  · exact squared_v1 v norm

theorem reduction_modulus : let n : ℝ := ((64 * 17 : ℕ) : ℝ)
    256 * Real.sqrt (2^73) * Real.sqrt (n * Real.logb 2 n) ≤ (Params.v1Modulus : ℝ) :=
  Params.ModuleSISGame.reduction_modulus

theorem report (seed : List UInt8) (out : List Bool)
    (wins : keySolutionWins 17 (2^19) Params.v1.chainMSIS seed out) :
    ∃ v : SeededKernelCoverage.Vector, (readOctets out).bind (RqC.decodeVec (2^19)) = some v ∧
      lift v ≠ 0 ∧
      (∀ k, ∑ i, polynomial (fun j => (lift v i j : ZMod Q)) * polynomial (matrix seed i k) = 0) ∧
      (∑ i, ∑ j, lift v i j ^ 2 : ℤ) ≤ 2^73 := by
  obtain ⟨v,decoded,valid⟩ := wins
  exact ⟨v,decoded,v1 seed v valid⟩

theorem constant_columns (A : Matrix (Fin 17) (Fin (2^19)) (NegaQ Params.v1Modulus 64))
    (s : Fin (2^19) → ZMod Params.v1Modulus) (nz : s ≠ 0)
    (ker : ConstantColumnSIS.columns A *ᵥ s = 0) (small : ∀ i, cabs (s i) ≤ Params.v1.chainMSIS) :
    IsMSISSolution (negaNorm Params.v1Modulus 64) A Params.v1.chainMSIS (ConstantColumnSIS.constant ∘ s) :=
  ConstantColumnSIS.lift A s nz ker small

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.ModuleSISCoefficients
