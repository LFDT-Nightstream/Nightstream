import ProtogaLattice.Proofs.Compression.Batch.Carry
import ProtogaLattice.Proofs.Compression.Batch.Coordinates
import ProtogaLattice.Proofs.Compression.Batch.Lane

/-! # Honest witnesses satisfy the batch equations -/

namespace ProtogaLattice.RoK.Batch

open Math Protocols Protocols.IVC Exec Exec.IVC Exec.Circuit Exec.IVC.Lane
attribute [local instance high] neZero_64
attribute [local irreducible] LaneIVC.stateHash LaneIVC.ppElems LaneIVC.fold
  Params.nega64ChallengeSet negaChallenges Duplex.hash LaneIVC.pp laneChallenges
local notation "Q" => Params.v1Modulus
set_option maxRecDepth 4096

variable {r κ l e p t : ℕ} [Fact (NonSquare Q r)]
  (X : LaneIVC Q r 64 64 κ 6 l e 4 p t)

namespace Run

variable (run : Run X) (lay : X.Layout) (base : X.b = 2) (cap : X.L = 64)
  (writes : X.FPrimeComplete lay) (valid : run.Valid X)

include base cap writes valid

theorem fresh (i : Fin 64) (hi : i ≤ run.last) :
    FreshOK (ℓ₀ := 6) (ℓ₁ := l) X ((run.path X lay).after i).fresh
      (packed (run.cells X lay) i) := by
  unfold packed
  simp only [run.active X lay i hi,RqC.ofRq_toRq]
  have h := run.honest X lay base cap writes valid i.val hi
  exact ⟨h.fresh.symm,h.norm,h.sat⟩

theorem short (i : Fin 64) :
    (negaNorm Q 64).vecNorm (run.cells X lay i) ≤ 1 := by
  by_cases hi : i ≤ run.last
  · have norm := (freshOK_spec (ℓ₀ := 6) (ℓ₁ := l)
      (run.fresh X lay base cap writes valid i hi)).2.1
    simp only [base,packed,RqC.toRq_ofRq] at norm
    exact norm
  · simp only [cells,ite_eq_right hi]
    exact (negaNorm Q 64).vecNorm_le_iff.mpr fun j => by simp [Math.NormModel.norm_zero]

theorem running_zero (i : Fin 64) (hi : i ≤ run.last) :
    ∀ j, runningEq X ((run.path X lay).after i).running
      (accumulate (weight X (run.path X lay)) (run.cells X lay) i.val) j = 0 := by
  apply And.left ((running_iff X _ _ (i.val*128)).mpr ?_)
  rw [run.running X lay base cap writes valid i.val hi]
  simp only [RqC.ofRq_toRq]
  have h := (run.honest X lay base cap writes valid i.val hi).acc
  rw [Nat.add_sub_cancel,Params.nega64ChallengeSet_T,base] at h
  exact h

end Run

end ProtogaLattice.RoK.Batch
