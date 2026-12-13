import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConfirmReading

/-! # A forward program for the confirmed row and report at sufficient clock -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype HistoryFoldCollision
open CheckpointBlockChosen (World Producer escape)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointGamma (E)
open CheckpointInitialBlock (rawInput)
open Lazy (Word)
open Restoration (confirmLimit confirmClock prioritize edit)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d L B s h : ℕ)
open CheckpointPermutation (Block trace_bound)
open CheckpointNestedBlock (Coin)
open Lazy (Demand Source firstCoins)
open RoK (OracleComp)
open Restoration (GammaWords decodeTape gammaTicks)

variable (w : Word (randomWidth B s h))
local notation "parts" => randomSplit B s h w
local notation "front" => gammaReading a seed A s h (parts).1
local notation "back" => samplerReading a seed A slack m n N d L B (parts).2

noncomputable def confirmPlan : OracleComp Block Block
    (Option (Submission a seed) × Option (E × ReturnProof a seed)) :=
  (front).bind fun x => (back).bind fun y =>
    match x.2,y with
    | some g,some (some e) =>
      (fun out => (x.1,out.map (g,·))) <$> Restoration.confirm a seed A g e
    | _,_ => .pure (x.1,none)

local notation "plan" => confirmPlan a seed A slack m n N d L B s h w
attribute [local irreducible] randomRun compact Restoration.program result Restoration.confirm randomSplit
variable (p : World) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
include budget

theorem plan_value (ticks : ℕ) (enough : confirmedLimit N n L B s h ≤ ticks) :
    (plan).run p = (result A (environment a seed p),
      (confirmedRun a seed A slack m n N d L B s h p w ticks).join) := by
  rw [confirmedRun,Restoration.pay,ite_eq_left (le_trans (Nat.le_add_right _ _) enough)]
  rw [random_exact a seed A slack m n N d L B s h budget p w _
    (Nat.le_sub_of_add_le' enough)]
  rw [confirmPlan,OracleComp.run_bind,(gamma_reading a seed A s h p _).1,
    OracleComp.run_bind,sampler_reading]
  dsimp only
  cases ((Restoration.program a seed A h (decodeTape s h (parts).1)).run p).1 with
  | none => rfl
  | some g =>
    rcases compact a seed A slack m n N d L p B (parts).2 with _|_|e
    · rfl
    · rfl
    · simp only [OracleComp.run_map,Restoration.confirm_clock a seed A g e p N budget]
      cases (Restoration.confirm a seed A g e).run p <;> rfl

theorem plan_queries :
    ((plan).trace p).length ≤ gammaTicks a seed A s h p (parts).1 +
      min L (N + pairCalls a seed A slack m (p,firstCoins slack m (parts).2)) + (N + (6 + N)) := by
  rw [confirmPlan,OracleComp.trace_bind,OracleComp.trace_bind,List.length_append,
    List.length_append,Nat.add_assoc,(gamma_reading a seed A s h p _).2]
  refine Nat.add_le_add (Nat.le_add_right _ _) (Nat.add_le_add
    (sampler_queries a seed A slack m n N d L B p _ budget) ?_)
  split
  next g e _ _ =>
    rw [OracleComp.trace_map]
    exact Restoration.confirm_queries a seed A g e p N budget
  · exact Nat.zero_le _

def forwardLimit (N L s h : ℕ) := Restoration.gammaLimit N s h + L + (N + (6 + N))

theorem plan_bound :
    ((plan).trace p).length ≤ forwardLimit N L s h :=
  (plan_queries a seed A slack m n N d L B s h w p budget).trans
    (Nat.add_le_add_right (Nat.add_le_add (Restoration.gamma_worst a seed A s h p _ N budget)
      (min_le_left _ _)) _)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
