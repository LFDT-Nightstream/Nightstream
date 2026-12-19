import ProtogaLattice.Proofs.History.Checkpoint.Ideal.BitCursor
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RequestedBound

/-! # The evidence algorithm on a single capped bit vector -/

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
local notation "S" => route a seed A slack m
local notation "R" => retained a seed A slack m
local notation "T" => Retry.Tape (Coins slack m N k) n
local notation "rate" => bitPrice slack k
local notation "rule" => select a seed A slack m
local notation "trial" => measuredDraw a seed A slack m N k rate
local notation "u" => 320+slack
local notation "v" => 1024*k
local notation "full" => recover a seed A slack m n N k rate
local notation "program" => limited a seed A slack m n N k
local notation "coinCode" => Equiv.refl (Coin slack)
local notation "packetCode" => Source.packetBits 1024 k

noncomputable def singleTape (p : World) (cap : ℕ) (t : Word cap) :=
  ((program p cap).consume coinCode packetCode cap t).join

local notation "runOne" => singleTape a seed A slack m n N k

noncomputable def tapeMiss (cap : ℕ) :=
  𝔼 p, 𝔼 t, indicator ((result A (environment a seed p)).isSome = true ∧ (runOne p cap t).join = none)

attribute [local irreducible] limited result recover

theorem single_sound (p : World) (cap : ℕ) (t : Word cap) (e : ReturnProof a seed)
    (got : runOne p cap t = some (some e)) :
    ∃ row, result A (environment a seed p) = some row ∧ Proves (statement a seed row.1) e := by
  obtain ⟨x,eq,h⟩ := Source.consume_total coinCode packetCode _ _
    (limited_fits a seed A slack m n N k p cap) t
  unfold singleTape at got
  rw [eq] at got
  change x = some (some e) at got
  subst x
  exact limited_sound a seed A slack m n N k p cap e h

theorem single_mean (p : World) (cap : ℕ) (g : Option (Option (ReturnProof a seed)) → ℝ) :
    (𝔼 t, g (runOne p cap t)) = (program p cap).law u v (fun x _ => g x) :=
  Source.consume_law coinCode packetCode _ _ (limited_fits a seed A slack m n N k p cap)
    (fun x => g x.join)

theorem single_law (p : World) (cap : ℕ) (g : Option (Option (ReturnProof a seed)) → ℝ) :
    (𝔼 t, g (runOne p cap t)) =
      𝔼 r, 𝔼 t : T, g (if (full (p,r) t).2 ≤ cap then some (full (p,r) t).1 else none) :=
  (single_mean a seed A slack m n N k p cap g).trans (limited_law a seed A slack m n N k p cap g)

theorem tape_miss (cap : ℕ) : tapeMiss a seed A slack m n N k cap = limitedMiss a seed A slack m n N k cap := by
  apply expect_congr rfl
  intro p _
  exact single_mean a seed A slack m n N k p cap
    (fun x => indicator ((result A (environment a seed p)).isSome = true ∧ x.join = none))

theorem tape_bound (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Q^5) (cap : ℕ) :
    tapeMiss a seed A slack m n N k cap ≤ returnBound N m n slack + samplingFee N m k slack +
      workBound N m slack rate / ((cap:ℝ)+1) :=
  (tape_miss a seed A slack m n N k cap).trans_le
    (limited_bound a seed A slack m n N k budget room cap)

noncomputable def otherLoss (slack m n N k cap : ℕ) : ℝ :=
  replayLoss N m slack + N / ((n:ℝ)+1) + samplingFee N m k slack +
    workBound N m slack (bitPrice slack k) / ((cap:ℝ)+1)

theorem split_tape (cap : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Q^5) :
    tapeMiss a seed A slack m n N k cap ≤
      predictedRate a seed A (guess a seed A slack m) + otherLoss slack m n N k cap := by
  rw [tape_miss,limited_miss]
  refine (over_work a seed A slack m n N k (bitPrice slack k) budget room cap).trans ?_
  refine (add_le_add (private_loss a seed A slack m n N k budget room) le_rfl).trans_eq ?_
  unfold otherLoss
  rw [← mul_div_assoc,mul_one]
  rw [← add_assoc (replayLoss N m slack),add_comm _ (predictedRate a seed A _),
    add_assoc (predictedRate a seed A _),add_assoc (predictedRate a seed A _)]

set_option maxRecDepth 4096
attribute [local irreducible] tapeMiss limitedMiss in
theorem tape_example
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) (2^20)) :
    tapeMiss a seed A 16 (2^142) (2^142) (2^20) 4 (2^178) < 1/(2:ℝ)^100 :=
  (tape_miss a seed A 16 (2^142) (2^142) (2^20) 4 (2^178)).trans_lt (limited_example a seed A budget)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
