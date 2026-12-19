import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Selection
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Accounting
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Mean

/-! # Adaptive predecessor recovery with a uniform permutation and finite first-query retries -/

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

open CheckpointPairPresence (retryCharge)
open CheckpointPairMean (meanLimit)

abbrev Sample (slack m : ℕ) := World × Bits slack m

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n : ℕ)

noncomputable def initial (i : Sample slack m) := environment a seed i.1

noncomputable def rerun (i : Sample slack m) :=
  environment a seed (replayWorld a seed A slack m i.1 i.2)

noncomputable def pairCalls (i : Sample slack m) :=
  ((CheckpointPairProgram.run a seed A slack m i.2).trace i.1).length

noncomputable def sources := active A (environment a seed)

theorem source_eq : active A (initial a seed slack m) = sources a seed A := by
  ext s
  simp only [sources,active,mem_biUnion,mem_univ,true_and,initial]
  constructor
  · exact fun ⟨i,h⟩ => ⟨i.1,h⟩
  · exact fun ⟨p,h⟩ => ⟨(p,Classical.choice inferInstance),h⟩

theorem original (i : Sample slack m) (t : Retry.Tape (Sample slack m) n) (e : Opening (2^19))
    (out : (run A (initial a seed slack m) (rerun a seed A slack m) n i t).1 = some e) :
    ∃ r, evalWithAnswerFn (CheckpointPermutation.answers i.1)
      (simulateQ (lower a seed) (verified a seed A)) = some r ∧
      recovered seed (statement a seed r.1) (openingEncoding.encode e) := by
  obtain ⟨r,ok,valid⟩ := original_evidence A (initial a seed slack m) (rerun a seed A slack m) n i t e out
  exact ⟨r,(original_result a seed A i.1).symm.trans ok,valid⟩

theorem first_loss (i : Sample slack m) :
    unpaired A (initial a seed slack m) (rerun a seed A slack m) i =
      CheckpointBlockYield.accepted a seed A i.1 - win (suppliedPair a seed A slack m i.1 i.2) := by
  let H := initial a seed slack m i
  let G := rerun a seed A slack m i
  rw [CheckpointBlockYield.accepted,forward_result]
  change indicator ((result A H).isSome = true ∧ attempt A H G = none) =
    (if (result A H).isSome then 1 else 0) - win (attempt A H G)
  cases h : attempt A H G with
  | none => cases result A H <;> simp [indicator,win]
  | some x =>
    have first : result A H = some x.val.first := by
      rw [← ((attempt_iff A H G x).mp h).1]
      exact x.property.accepted
    simp [indicator,win,first]

variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Q^5)
include budget room

theorem initial_miss :
    (𝔼 i, unpaired A (initial a seed slack m) (rerun a seed A slack m) i) ≤ retryCharge N m slack := by
  have h := pair_rate a seed A slack m N budget room
  rw [← univ_product_univ,expect_product]
  simp only [first_loss,expect_sub_distrib,Fintype.expect_const]
  linarith only [h]

theorem transfer :
    (𝔼 i, 𝔼 t, failure A (initial a seed slack m) (rerun a seed A slack m) n i t) ≤
      retryCharge N m slack + (𝔼 i, aliasLoss A (initial a seed slack m) (rerun a seed A slack m) i) +
        ∑ s ∈ sources a seed A, (worstRead A (environment a seed) s + 1/((n:ℝ)+1)) := by
  have h := loss A (initial a seed slack m) (rerun a seed A slack m) n
  rw [source_eq] at h
  refine h.trans (add_le_add (add_le_add (initial_miss a seed A slack m N budget room) le_rfl) ?_)
  refine sum_le_sum fun s _ => ?_
  exact add_le_add (same_worst (B := Coin slack) A (environment a seed) s m).le le_rfl

theorem trace_charge :
    (𝔼 i, 𝔼 t, (total A (initial a seed slack m) (rerun a seed A slack m) n
      (pairCalls a seed A slack m) i t:ℝ)) ≤ ((sources a seed A).card + 1:ℝ) * meanLimit N m slack := by
  have h := expected A (initial a seed slack m) (rerun a seed A slack m) n (pairCalls a seed A slack m)
  rw [source_eq] at h
  refine h.trans (mul_le_mul_of_nonneg_left ?_ (by positivity))
  rw [← univ_product_univ,expect_product]
  have avg := CheckpointPairMean.calls a seed A N slack m budget room
  simp only [CheckpointPairOpening.trace] at avg
  exact avg

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
