import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReadBudget
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Calls

/-! # A nonempty accepted experiment forces the v1 sum-check query budget -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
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

open HistoryAddressPrefixes
open CheckpointFileSchedule (absorbTranscript suffix_ops)
open CheckpointPairPresence (retryCharge)
open RoK.Duplex (callsFrom stepCalls squeezeCalls)
open RoK.PermQuery (answer)

theorem round_calls (rows : List (List UInt8)) (pre rest : Exec.Transcript)
    (pos : Fin 13 × Fin 13) :
    rows.length ≤ callsFrom pos ((pre ++ (rows.map roundOps).flatten ++ rest).map (Duplex.opOf (q := Q))) := by
  induction pre generalizing pos with
  | cons op pre ih =>
    rw [List.cons_append,List.cons_append,List.map_cons,callsFrom]
    exact (ih _).trans (Nat.le_add_left _ _)
  | nil =>
    rw [List.nil_append]
    induction rows generalizing pos with
    | nil => exact Nat.zero_le _
    | cons m rows ih =>
      have op : Duplex.opOf (q := Q) (squeeze "sum/r" kindE 1) = .squeeze 2 := rfl
      have step : Duplex.opOf (q := Q) (absorb "sum/round" m) = .absorb (Duplex.elemsOfBytes m) := rfl
      simp only [List.length_cons,List.map_cons,List.flatten_cons,roundOps,List.cons_append,
        List.nil_append,op,step,callsFrom,stepCalls]
      apply le_trans _ (Nat.le_add_left _ _)
      exact (Nat.succ_le_succ (ih _)).trans_eq (Nat.add_comm _ 1)

variable (a : Application) (seed : List UInt8)

theorem input_floor (f : File a seed) : 25 ≤ inputCalls a seed f := by
  let pre := CheckpointInitialBlock.absorbedOps a seed f ++
    [squeeze "sum/alpha" kindE 25,squeeze "sum/beta" kindE 6,squeeze "sum/gamma" kindE 1]
  let rest := [absorb "sum/values" f.proof.valueBytes,squeeze "sum/lambda" kindE 3,
    absorb "sum/claims" f.proof.claimBytes,squeeze "fold/sigma" kindC 1,squeeze "fold/delta" kindC 1,
    absorb "fold/F" (RqC.encodeVec f.proof.F)]
  have eq : absorbTranscript a seed f = pre ++ (f.proof.roundBytes.map roundOps).flatten ++ rest := by
    apply List.append_cancel_right (bs := [squeeze "fold/alpha" kindC 1,LaneFinalFork.request])
    rw [← suffix_ops,CheckpointInitialBlock.file_ops]
    simp only [pre,rest,CheckpointInitialBlock.tail,blocks,List.flatten_append,List.flatten_cons,
      List.flatten_nil,List.append_assoc,List.cons_append,List.nil_append,List.append_nil]
    rfl
  change 25 ≤ addressCalls (absorbTranscript a seed f)
  rw [eq,show 25 = f.proof.roundBytes.length by simp [StackProof.roundBytes]]
  exact round_calls _ pre rest (0,Fin.last 12)

variable (A : Producer a seed) (N : ℕ)
  (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (p : World) (r : Submission a seed) (ok : result A (environment a seed p) = some r)
include budget ok

theorem accepted_floor : 25 ≤ N := by
  have row := (forward_result a seed A p).trans ok
  exact (input_floor a seed r.1).trans (CheckpointPairCalls.address_bound a seed A N p r row budget)

theorem retry_floor (m slack : ℕ) : (25:ℝ)/(m+1) ≤ retryCharge N m slack := by
  have lo : (25:ℝ) ≤ N := by exact_mod_cast accepted_floor a seed A N budget p r ok
  have paid : (1:ℝ)/(m+1) ≤ CheckpointBlockVisit.loss N m + m*(1/2^slack) := by
    unfold CheckpointBlockVisit.loss
    exact le_add_of_le_of_nonneg (le_add_of_nonneg_right (by positivity)) (by positivity)
  unfold retryCharge
  rw [div_eq_mul_one_div (25:ℝ)]
  exact (mul_le_mul lo paid (by positivity) (by positivity)).trans (le_add_of_nonneg_left
    (by unfold CheckpointBlockChosen.capacityLoss; positivity))

set_option maxRecDepth 4000
theorem seven_floor (slack : ℕ) : (25:ℝ)/8 ≤ retryCharge N 7 slack := by
  simpa only [Nat.cast_ofNat,show (7:ℝ)+1 = 8 by norm_num] using retry_floor a seed A N budget p r ok 7 slack

theorem retry_target (m slack : ℕ) (small : retryCharge N m slack < 1/(2:ℝ)^100) :
    25*2^100 < m+1 := by
  have h := (retry_floor a seed A N budget p r ok m slack).trans_lt small
  rw [div_lt_div_iff₀ (by positivity) (by positivity),one_mul] at h
  exact_mod_cast h

theorem read_component (room : N < Q^5) : 1/(2:ℝ)^120 ≤ readFee N := by
  have lo := accepted_floor a seed A N budget p r ok
  exact le_of_not_gt fun h => (show ¬ N ≤ 1 by omega) ((read_threshold N room).2.mp h)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
