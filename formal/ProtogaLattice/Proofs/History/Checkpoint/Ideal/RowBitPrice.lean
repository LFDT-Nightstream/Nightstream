import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PrivateMean
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowBitOutput
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PairCharge

/-! # Bit cost of replaying one selected row -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointFullOutput (blockCodec)
open Lazy (Plan Demand Source pairDraws)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d : ℕ)
local notation "u" => 320+slack
local notation "v" => 1024*d
local notation "V" => visited a seed A slack m
local notation "P" => pick a seed A slack m
local notation "drawsUsed" => pairDraws a seed A slack m
variable (k : VisitKey) (i : Sample slack m)

noncomputable def scanPrice := v * scan a seed A slack m i
noncomputable def replayPrice : ℝ :=
  ((v:ℕ):ℝ) * replay a seed A slack m i + ((u:ℕ):ℝ) * drawsUsed i

theorem replayPrice_nonneg : 0 ≤ replayPrice a seed A slack m d i := by
  unfold replayPrice
  positivity

attribute [local irreducible] Restoration.selection Restoration.reading pairDraws

theorem original_retries :
    ((originalPlan a seed A slack m).supply i.2).retries i.1 ≤ drawsUsed i := by
  rw [originalPlan,Demand.supply_then,Plan.retries_then]
  cases (Restoration.selection a seed A).run i.1 with
  | none => exact Nat.zero_le _
  | some k =>
    simp only [readingPlan,Demand.supply_map,Demand.supply_pair,Plan.retries_map,Plan.retries_pair]
    unfold pairDraws
    exact le_rfl

theorem trial_retries :
    ((trialPlan a seed A slack m k).supply i.2).retries i.1 =
      if P i = some k then drawsUsed i else 0 := by
  rw [trialPlan,Demand.supply_then,Plan.retries_then,pick]
  split
  · simp only [readingPlan,Demand.supply_map,Demand.supply_pair,Plan.retries_map,Plan.retries_pair]
    unfold pairDraws
    rfl
  · rfl

theorem trial_bill (b : ℝ) :
    Source.bill u v (fun x => if x.isSome then 0 else b)
      ((trialPlan a seed A slack m k).supply i.2) i.1 =
    (scanPrice a seed A slack m d i:ℝ) + if P i = some k then replayPrice a seed A slack m d i else b := by
  rw [Source.bill,Plan.ideal_eq,trial_plan,trial_retries]
  have h := observed a seed A slack m k i
  have hv := congrArg Prod.fst h
  have hc := congrArg Prod.snd h
  dsimp only at hv hc
  rw [hv,hc]
  unfold view scanPrice replayPrice
  split <;> simp
  ring

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
