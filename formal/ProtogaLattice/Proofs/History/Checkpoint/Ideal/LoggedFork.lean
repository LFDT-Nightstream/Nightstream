import ProtogaLattice.Proofs.History.Checkpoint.Ideal.CriticalData

/-! # Returning exactly the original evidence using the recorded files and endpoints -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointFullOutput CheckpointPairFuel
open Math Relations Protocols RoK
attribute [local irreducible] Good candidate collision certificate fitLine kernelOf critical
variable {a : Application} {seed : List UInt8} {A : Producer a seed}

abbrev Saved (a : Application) (seed : List UInt8) := File a seed × File a seed × CriticalData

noncomputable def saveFork (x : Fork a seed A) : Saved a seed := (x.val.first.1,x.val.second.1,critical x)

def inconsistent (x : Saved a seed) : Prop :=
  x.1.running ≠ x.2.1.running ∧
    (a.lane seed).xof.digest x.1.running = (a.lane seed).xof.digest x.2.1.running

noncomputable def joinSaved (x y : Saved a seed) : Option (ReturnProof a seed) :=
  let s := statement a seed x.1
  if ¬ inconsistent x then
    if Good seed s (fitLine x.2.2) then some (.inl (witness (fitLine x.2.2)))
    else if statement a seed y.1 = s then
      if ¬ inconsistent y then
        if fitLine x.2.2 = fitLine y.2.2 then none
        else some (.inl (breakEvidence (kernelOf x.2.2 y.2.2)))
      else some (.inr (y.1,y.2.1))
    else some (.inr (x.1,y.1))
  else some (.inr (x.1,x.2.1))

theorem join_saved (x y : Fork a seed A) : joinSaved (saveFork x) (saveFork y) = joinForks x y := by
  have eq (z : Fork a seed A) : inconsistent (saveFork z) = DigestCollision z := rfl
  have stmt (z : Fork a seed A) : statement a seed (saveFork z).1 = input z := rfl
  simp only [joinSaved,eq,stmt,joinForks]
  by_cases c : ¬DigestCollision x
  · rw [ite_eq_left c,dite_eq_left c]
    have left : (saveFork x).2.2 = endpointsOf (certificate x c) := (critical_endpoints x c).symm
    simp only [left,fit_endpoints]
    split
    · rfl
    · by_cases h : input y = input x
      · rw [ite_eq_left h,dite_eq_left h]
        by_cases d : ¬DigestCollision y
        · rw [ite_eq_left d,dite_eq_left d]
          let v : Certificate seed (input x) := h ▸ certificate y d
          have right : (saveFork y).2.2 = endpointsOf v :=
            (critical_endpoints y d).symm.trans (endpoints_cast (certificate y d) h).symm
          simp only [right,fit_endpoints,kernel_endpoints]
          rfl
        · rw [ite_eq_right d,dite_eq_right d]; rfl
      · rw [ite_eq_right h,dite_eq_right h]; rfl
  · rw [ite_eq_right c,dite_eq_right c]; rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
