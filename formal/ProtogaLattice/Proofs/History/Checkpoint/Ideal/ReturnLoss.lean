import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReturnTrial

/-! # Joint recovery loss for a predictor fixed at the initial visit -/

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
open FinalResponse
attribute [local irreducible] candidate Good certificate joinForks retained visitKey
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n : ℕ)
local notation "V" => visited a seed A slack m
local notation "S" => route a seed A slack m
local notation "R" => retained a seed A slack m
attribute [local irreducible] BadRead Hit

abbrev Predictor (seed : List UInt8) := VisitKey → Option (Statement seed × Openings)

def PredictedRead (g : Predictor seed) (p : World) :=
  ∃ r w, result A (environment a seed p) = some r ∧
    g (visitKey a seed A p (CheckpointInitialBlock.rawInput a seed r.1 p)) = some (statement a seed r.1,w) ∧
    BadRead A (environment a seed p) (statement a seed r.1) w

noncomputable def predictedRate (g : Predictor seed) :=
  𝔼 p, indicator (¬escape a seed A p ∧ PredictedRead a seed A g p)

noncomputable def guess := prediction V S (labels a seed A slack m)

theorem invalid_read (x : Fork a seed A) (c : ¬ DigestCollision x)
    (bad : ¬Good seed (input x) (candidate (certificate x c))) :
    BadRead A x.val.original (input x) (candidate (certificate x c)) := by
  have got : trial A x.val.original x.val.replay (input x) = some (certificate x c) := by
    have h := (attempt_iff A x.val.original x.val.replay x).mpr ⟨rfl,rfl⟩
    simp only [trial,h,Option.bind_some,project,dite_eq_left c,↓reduceDIte]
  exact located A _ _ _ _ got _ (detected _ (allowed A _ _ _ _ got) bad)

theorem label_eq {Ω L : Type} (label : Ω → Option L) (v : Option L) (i : Ω)
    (same : sameLabel label v i = true) : (label i).isSome = true ∧ label i = v := by
  simp only [sameLabel,Bool.and_eq_true,decide_eq_true_eq] at same
  exact ⟨same.2.symm ▸ same.1,same.2⟩

theorem predicted (i : Sample slack m) :
    atReturn S (forecast V S (labels a seed A slack m)) i ≤
      indicator (¬escape a seed A i.1 ∧ PredictedRead a seed A (guess a seed A slack m) i.1) := by
  have pos (u : Prop) : 0 ≤ indicator u := by unfold indicator; split <;> norm_num
  unfold atReturn
  cases hit : S i with
  | none => exact pos _
  | some k =>
    obtain ⟨x,ok,rfl⟩ := (retained_route a seed A slack m i k).mp hit
    obtain ⟨clean,out,orig,_⟩ := retained_origin a seed A slack m i x ok
    simp only [Option.map_some,Option.getD_some,forecast]
    split
    next yes =>
      obtain ⟨h,eq⟩ := label_eq _ _ _ yes
      simp only [labels,ok,Option.bind_some,invalidLabel] at eq h
      split at eq
      next c =>
        split at eq
        next good => simp [dite_eq_left c,good] at h
        next bad =>
          have read := invalid_read a seed A x c bad
          rw [orig] at read
          exact (ite_eq_left (show ¬escape a seed A i.1 ∧ PredictedRead a seed A (guess a seed A slack m) i.1
            from ⟨clean,x.val.first,_,out,eq.symm,read⟩)).symm.le
      next no => simp [no] at h
    next => exact pos _

variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Q^5)
include budget room

theorem return_loss :
    (𝔼 i, returnFailure a seed A slack m n i) ≤ replayLoss N m slack +
      (N * (1/((n:ℝ)+1)) + predictedRate a seed A (guess a seed A slack m)) := by
  unfold returnFailure
  rw [expect_add_distrib]
  refine add_le_add (drop_bound a seed A slack m N budget room) ?_
  have rate := prediction_bound V S (labels a seed A slack m) (route_cover a seed A slack m)
    N (fun i => visit_limit a seed A N budget i.1) n
  refine le_trans ?_ (rate.trans (add_le_add le_rfl ?_))
  · apply expect_le_expect
    intro i _
    unfold atReturn
    cases h : S i with
    | none => exact le_rfl
    | some k => exact missed_return a seed A slack m n k i h
  · apply le_trans (expect_le_expect fun i _ => predicted a seed A slack m i)
    rw [← univ_product_univ,expect_product]
    simp only [Fintype.expect_const,predictedRate,le_rfl]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
