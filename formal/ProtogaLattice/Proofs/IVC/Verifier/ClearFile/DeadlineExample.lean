import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.DeadlineWork
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.ProducerExample

/-! # A one-query producer with 1538 transitions and with zero fuel -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Deadline
open Protocols.IVC Producer Kind14History CheckpointChosenTape Kind14Verifier
open CheckpointPermutation (Block)
open CheckpointBlockChosen (World)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] positiveBytes changedBytes
local notation "fixed" => CheckpointDeployedWorld.world
set_option maxRecDepth 4096

theorem no_time (D : Device) (r : Fin D.width → Bool) (z : Seed) :
    ({D with fuel := 0} : Device).tree r z = .pure [] := by
  cases D with
  | mk M finite n bs u => cases bs <;> rfl

theorem clocked (z : Seed) (ask : Block) :
    ∃ (D : Device) (r : Fin D.width → Bool) (P : World),
      D.bill < 2^100 ∧ D.width = 0 ∧ D.replies = [0] ∧ D.fuel = 1538 ∧
      (D.tree r z).trace fixed = [(ask,fixed ask)] ∧ (D.tree r z).run fixed = positiveBytes z ∧
      (D.tree r z).trace P = [(ask,P ask)] ∧ (D.tree r z).run P = changedBytes z := by
  obtain ⟨B,P,⟨tape,C,size⟩,run⟩ := responsive z ask
  let D := device (p := bitProfile) C 1 (bitProfile.time.eval 256)
  have charge : D.bill ≤ cost bitProfile 1 :=
    Nat.le_of_add_le_add_right (bill C tape size 1 (bitProfile.time.eval 256))
  have fuel : D.fuel = 1538 := by
    change bitProfile.time.eval 256 + later bitProfile 1 256 = 1538
    simp [bitProfile,later,Polynomial.eval_add]
  have room : initialSteps (p := bitProfile) C z default ≤ bitProfile.time.eval 256 := by
    let x := seedBits (List.ofFn z)
    have len : x.length = 256 := input_length z
    have bound := C.expected x
    rw [len] at bound
    simp only [pow_zero,mul_one] at bound
    exact (Finset.single_le_sum (f := C.steps x) (fun _ _ => Nat.zero_le _)
      (Finset.mem_univ (fun i => (default : Tape (fun _ => 0)) (Fin.cast (congrArg (fun _ => 0) len) i)))).trans bound
  refine ⟨D,default,P,charge.trans_lt bit_cost,rfl,rfl,fuel,?_⟩
  have eq : D.tree default z = original B 1 z default := exact_tree C tape 1 _ z default room
  rw [eq]
  obtain ⟨tr,out,tr',out',_⟩ := run default
  exact ⟨tr,out,tr',out'⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Deadline
