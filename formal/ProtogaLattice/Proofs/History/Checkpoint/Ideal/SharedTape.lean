import ProtogaLattice.Proofs.History.Checkpoint.Ideal.BatchBudget
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.BitRecovery
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ShortBudget

/-! # Joint failure over all accepted projections on one permutation and one private tape -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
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
noncomputable def sharedLoss (slack m n N k cap : ℕ) :=
  predictionFee N + 64 * otherLoss slack m n N k cap

variable (a : Application) (seed : List UInt8) (A : Fin 64 → Producer a seed)
  (slack m n N k cap : ℕ)
local notation "runOne" => fun i => singleTape a seed (A i) slack m n N k

def MissedRow (p : World) (t : Word cap) :=
  ∃ i r, result (A i) (environment a seed p) = some r ∧
    ¬ ∃ e, (runOne) i p cap t = some (some e) ∧ Proves (statement a seed r.1) e

noncomputable def anyMiss :=
  𝔼 p, 𝔼 t, indicator (MissedRow a seed A slack m n N k cap p t)

theorem joint_union : anyMiss a seed A slack m n N k cap ≤
    ∑ i, tapeMiss a seed (A i) slack m n N k cap := by
  unfold anyMiss tapeMiss
  rw [← expect_sum_comm]
  apply expect_le_expect
  intro p _
  rw [← expect_sum_comm]
  apply expect_le_expect
  intro t _
  have pos (P : Prop) : 0 ≤ indicator P := by unfold indicator; split <;> norm_num
  by_cases miss : MissedRow a seed A slack m n N k cap p t
  · rw [indicator,ite_eq_left miss]
    obtain ⟨i,r,ok,failed⟩ := miss
    refine le_trans ?_ (single_le_sum (fun _ _ => pos _) (mem_univ i))
    have empty : ((runOne) i p cap t).join = none := by
      cases got : (runOne) i p cap t with
      | none => rfl
      | some z =>
        cases z with
        | none => rfl
        | some e =>
          obtain ⟨u,yes,proof⟩ := single_sound a seed (A i) slack m n N k p cap t e got
          cases Option.some.inj (yes.symm.trans ok)
          exact (failed ⟨e,got,proof⟩).elim
    rw [ok,empty]
    exact (ite_eq_left (show (some r).isSome = true ∧ (none : Option (ReturnProof a seed)) = none
      from ⟨rfl,rfl⟩)).symm.le
  · rw [indicator,ite_eq_right miss]
    exact sum_nonneg fun _ _ => pos _

theorem shared_sum (indexed : IndexedRows a seed A)
    (budget : ∀ i, MixedBound (CheckpointPermutation.guard a seed (verified a seed (A i))) N)
    (room : N < Q^5) (cover : StageBudget a seed A N) :
    (∑ i, tapeMiss a seed (A i) slack m n N k cap) ≤ sharedLoss slack m n N k cap := by
  refine (sum_le_sum (s := univ) fun i _ =>
    split_tape a seed (A i) slack m n N k cap (budget i) room).trans ?_
  rw [sum_add_distrib,sum_const,nsmul_eq_mul,card_univ,Fintype.card_fin]
  exact add_le_add (shared_reads a seed A indexed N budget room cover
    (fun i => guess a seed (A i) slack m)) (by norm_num)

theorem shared_miss (indexed : IndexedRows a seed A)
    (budget : ∀ i, MixedBound (CheckpointPermutation.guard a seed (verified a seed (A i))) N)
    (room : N < Q^5) (cover : StageBudget a seed A N) :
    anyMiss a seed A slack m n N k cap ≤ sharedLoss slack m n N k cap :=
  (joint_union a seed A slack m n N k cap).trans
    (shared_sum a seed A slack m n N k cap indexed budget room cover)

variable (B : Batch a seed) (S : ℕ)
local notation "rows" => projection a seed B

theorem batch_miss (bound : MixedBound B S) (room : S + 69615 < Q^5) :
    anyMiss a seed (rows) slack m n (S + 69615) k cap ≤ sharedLoss slack m n (S + 69615) k cap :=
  shared_miss a seed (rows) slack m n (S + 69615) k cap (projection_index a seed B)
    (projection_budget a seed B S bound) room (batch_stages a seed B S bound)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
