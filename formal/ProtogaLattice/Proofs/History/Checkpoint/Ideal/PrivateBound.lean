import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PrivateEvidence
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SamplingBudget

/-! # Accepted original statements left without evidence after finite private replay -/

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
attribute [local irreducible] Good candidate joinForks retained visitKey
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N k : ℕ)
local notation "V" => visited a seed A slack m
local notation "R" => retained a seed A slack m
local notation "S" => route a seed A slack m
local notation "B" => rebuild a seed slack m
local notation "L" => labels a seed A slack m
local notation "O" => observe a seed A slack m
local notation "rule" => select a seed A slack m
local notation "loss" => joinLoss a seed A slack m

theorem risk_predictor (key : VisitKey) (i : Sample slack m) (hit : S i = some key) :
    idealRisk a seed A slack m n loss key i ≤ unresolved V S L n key i := by
  obtain ⟨x,hx,_⟩ := (retained_route a seed A slack m i key).mp hit
  apply expect_le_expect
  intro t _
  change withAbort _ (seek V S n key t).1 ≤ _
  cases found : (seek V S n key t).1 with
  | none => exact le_rfl
  | some j =>
    let u := B (O j.val)
    have same := replay_log a seed A slack m j.val
    have selected : S u = some key := (route_preserved a seed A slack m u j.val same).trans
      (seek_selected V S n key t j found)
    obtain ⟨y,hy,_⟩ := (retained_route a seed A slack m u key).mp selected
    have h : L j.val = invalidLabel y := by
      rw [← label_preserved a seed A slack m u j.val same,labels,hy,Option.bind_some]
    change indicator (joinLog a seed A slack m i (O j.val) = none) ≤ _
    change indicator (((R i).bind fun w => (R u).bind (joinForks w)) = none) ≤ _
    rw [hx,hy,Option.bind_some,Option.bind_some,indicator]
    split
    next miss =>
      obtain ⟨yes,eq⟩ := join_miss x y miss
      have orig : L i = invalidLabel x := by rw [labels,hx,Option.bind_some]
      simp only [Retry.miss,repeatsAt,sameLabel,orig,h,eq,yes,decide_true,Bool.and_self,ite_true,le_refl]
    next => rw [Retry.miss]; split <;> norm_num

noncomputable def failure :=
  𝔼 i, (dropped a seed A slack m i + atReturn S (privateMiss a seed A slack m n N k) i)

theorem private_loss (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Q^5) :
    failure a seed A slack m n N k ≤ replayLoss N m slack +
      (N * (1/((n:ℝ)+1)) + predictedRate a seed A (guess a seed A slack m)) + samplingFee N m k slack := by
  have pos : ∀ key i v, 0 ≤ loss key i v := by
    intros
    unfold joinLoss indicator
    split <;> norm_num
  have transfer := average_risk a seed A slack m n N k rule loss budget
    (recognizes a seed A slack m) pos room
  have price := prediction_bound V S L (route_cover a seed A slack m) N
    (fun i => visit_limit a seed A N budget i.1) n
  have read : (𝔼 i, atReturn S (forecast V S L) i) ≤ predictedRate a seed A (guess a seed A slack m) := by
    apply le_trans (expect_le_expect fun i _ => predicted a seed A slack m i)
    rw [← univ_product_univ,expect_product]
    simp only [Fintype.expect_const,predictedRate,le_rfl]
  unfold failure
  rw [expect_add_distrib,add_assoc (replayLoss N m slack)]
  refine add_le_add (drop_bound a seed A slack m N budget room) ?_
  refine le_trans ?_ (transfer.trans (add_le_add ?_ le_rfl))
  · apply expect_le_expect
    intro i _
    unfold atReturn
    cases S i with
    | none => exact le_rfl
    | some key => exact miss_le a seed A slack m n N k key i
  · refine le_trans ?_ (price.trans (add_le_add le_rfl read))
    apply expect_le_expect
    intro i _
    unfold atReturn
    cases h : S i with
    | none => exact le_rfl
    | some key => exact risk_predictor a seed A slack m n key i h

theorem private_failure (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Q^5) :
    failure a seed A slack m n N k ≤ returnBound N m n slack + samplingFee N m k slack :=
  (private_loss a seed A slack m n N k budget room).trans
    (add_le_add (add_le_add le_rfl (add_le_add le_rfl (predicted_read a seed A _ N budget room))) le_rfl)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
