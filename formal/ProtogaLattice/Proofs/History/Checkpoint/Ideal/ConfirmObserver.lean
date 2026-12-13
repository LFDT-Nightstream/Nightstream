import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConfirmPlan

/-! # A bounded forward log determines the original submission, gamma and confirmed report -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointGamma (E)
open SeededRecursiveUpdate (Seed)
open Rows.Sampler (randomWidth confirmedRun confirmedLimit confirmPlan forwardLimit confirmedRate)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

open CheckpointPairFuel (cutoff cutoff_bound)
open CheckpointPermutation (Block)
open RoK (OracleComp)

theorem cutoff_prefix {X Y Z : Type} (P : OracleComp X Y (Option Z)) (p : X → Y) (n : ℕ) :
    (cutoff n P).trace p = (P.trace p).take n := by
  induction n generalizing P with
  | zero => cases P <;> rfl
  | succ n ih =>
    cases P with
    | pure => rfl
    | query x k => exact congrArg ((x,p x) :: ·) (ih (k (p x)))

variable {b : ℕ} (F : Family b) (slack m n N d L B s h ticks : ℕ)
local notation "width" => randomWidth B s h

noncomputable def watchConfirmed : Observer b width (forwardLimit N L s h) := fun z t w =>
  ⟨(fun _ => ()) <$> cutoff (forwardLimit N L s h) (some <$> (confirmPlan (F z t).1 (List.ofFn z) (F z t).2 slack m n N d L B s h w)), (cutoff_bound ..).map⟩

local notation "observer" => watchConfirmed F slack m n N d L B s h

abbrev Outcome := Σ a : Application, Σ seed : List UInt8,
  Option (Submission a seed) × Option (E × ReturnProof a seed)

noncomputable def outcome (x : Trial b width) : Outcome :=
  let a := (F x.1 x.2.1).1
  let A := (F x.1 x.2.1).2
  let seed := List.ofFn x.1
  ⟨a,seed,result A (environment a seed x.2.2.1),
    (confirmedRun a seed A slack m n N d L B s h x.2.2.1 x.2.2.2 ticks).join⟩

def asEntry (r : Outcome) : Entry := ⟨r.1,r.2.1,r.2.2.2.map Prod.snd⟩

local notation "entries" => outcome F slack m n N d L B s h ticks


noncomputable def recover (xs : List Bool) := (readTrial b width xs).map entries

theorem input_size (x : Trial b width) :
    (observed observer x).length ≤ 256 + b + width + 2048 * forwardLimit N L s h :=
  observed_size observer x

variable (budget : Guarded F N)
include budget

theorem watch_trace (z : Seed) (t : Word b) (w : Word width) (p : World) :
    ((observer z t w).val.trace p) = ((confirmPlan (F z t).1 (List.ofFn z) (F z t).2 slack m n N d L B s h w).trace p) := by
  simp only [watchConfirmed,OracleComp.trace_map,cutoff_prefix]
  exact List.take_of_length_le (Rows.Sampler.plan_bound _ _ _ slack m n N d L B s h w p (budget z t))

theorem reconstruct (enough : confirmedLimit N n L B s h ≤ ticks) (x : Trial b width) :
    recover F slack m n N d L B s h ticks (observed observer x) = some (entries x) := by
  obtain ⟨z,t,p,w⟩ := x
  rw [recover,read_observation,watch_trace F slack m n N d L B s h budget]
  have same := congrArg Prod.fst (record_extend (confirmPlan (F z t).1 (List.ofFn z) (F z t).2 slack m n N d L B s h w) p)
  simp only [Lazy.record,Rows.Sampler.plan_value _ _ _ slack m n N d L B s h w _ (budget z t) ticks enough] at same
  simp only [Option.map_some,outcome,same]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
