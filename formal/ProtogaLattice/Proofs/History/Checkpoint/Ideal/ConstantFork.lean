import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConstantOpening

/-! # Two private forks of a fixed submission yield the same invalid candidate -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockVisit CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointReachedPair CheckpointVerifierBudget AdaptiveChildStage LaneCost
open CheckpointFullOutput
open CheckpointPairFuel (limit)
open CheckpointBlockChosen (Row)

theorem candidate_cast {seed : List UInt8} {s t : Statement seed} (same : s = t)
    (b : Certificate seed s) : candidate (same ▸ b : Certificate seed t) = candidate b := by
  subst t
  rfl

variable {a : Application} {seed : List UInt8} {A : Producer a seed}
variable (x y : Fork a seed A)

attribute [local irreducible] candidate Good certificate

theorem repeated_join (xx : x.val.second = x.val.first) (yy : y.val.second = y.val.first)
    (yx : y.val.first = x.val.first) : joinForks x y = none := by
  have cx : ¬DigestCollision x := fun h => h.1 (by rw [xx])
  have cy : ¬DigestCollision y := fun h => h.1 (by rw [yy])
  have eq : Byte.input y = Byte.input x := by rw [Byte.input,Byte.input,yx]
  have same : candidate (certificate x cx) =
      candidate (eq ▸ certificate y cy : Certificate seed (Byte.input x)) := by
    rw [candidate_cast,repeated_candidate x xx cx,repeated_candidate y yy cy,yx]
  simp only [joinForks,dite_eq_left cx,ite_eq_right (repeated_invalid x xx cx),dite_eq_left eq,
    dite_eq_left cy,ite_eq_left same]

variable (r : Row a seed) (fixed : CheckpointFixedRow.Returns a seed A r)
  (slack m : ℕ)
include fixed

theorem fixed_checked (p : World) (s : Row a seed) (ok : result A (environment a seed p) = some s) :
    s = r :=
  CheckpointFixedRow.fixed_output a seed p A r s fixed ((original_result a seed A p).symm.trans ok)

theorem fixed_fork (i : Sample slack m) (hit : retained a seed A slack m i = some x) :
    x.val.first = r ∧ x.val.second = r := by
  obtain ⟨_,first,_,second⟩ := retained_origin a seed A slack m i x hit
  have repeated : result A x.val.replay = some x.val.second := x.property.repeated
  rw [second] at repeated
  exact ⟨fixed_checked r fixed i.1 _ first,
    fixed_checked r fixed (replayWorld a seed A slack m i.1 i.2) _ repeated⟩

theorem fixed_join (i j : Sample slack m) (u v : Fork a seed A)
    (left : retained a seed A slack m i = some u) (right : retained a seed A slack m j = some v) :
    joinForks u v = none := by
  obtain ⟨a₁,a₂⟩ := fixed_fork u r fixed slack m i left
  obtain ⟨b₁,b₂⟩ := fixed_fork v r fixed slack m j right
  exact repeated_join u v (a₂.trans a₁.symm) (b₂.trans b₁.symm) (b₁.trans a₁.symm)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
