import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LogRecovery

/-! # The observer bits determine both the checked original row and the extractor output -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointPermutation (Block)
attribute [local irreducible] result singleTape readTrial extend packed
variable {b : ℕ} (F : Family b) (slack m n N k cap : ℕ)

abbrev CheckedEntry := Σ a : Application, Σ s : List UInt8, Option (Submission a s) × Option (ReturnProof a s)

noncomputable def checkedEntry (x : Trial b cap) : CheckedEntry :=
  let P := F x.1 x.2.1
  let seed := List.ofFn x.1
  ⟨P.1,seed,result P.2 (environment P.1 seed x.2.2.1),
    delivered P.1 seed P.2 slack m n N k cap x.2.2.1 x.2.2.2⟩

def entryOf (e : CheckedEntry) : Entry := ⟨e.1,e.2.1,e.2.2.2⟩

noncomputable def replayBits (xs : List Bool) : Option CheckedEntry :=
  (readTrial b cap xs).map (checkedEntry F slack m n N k cap)

noncomputable def replayReport (xs : List Bool) : List Bool :=
  ((replayBits F slack m n N k cap xs).map (packed ∘ entryOf)).getD []

local notation "obs" => watch F slack m N cap
local notation "recall" => replayBits F slack m n N k cap

theorem reconstruct (budget : Guarded F N) (x : Trial b cap) :
    recall (observed obs x) = some (checkedEntry F slack m n N k cap x) := by
  obtain ⟨z,t,p,u⟩ := x
  rw [replayBits,read_observation,watch_trace F slack m N cap z t u p budget,Option.map_some]
  let P := publicPlan (F z t).1 (List.ofFn z) (F z t).2 slack m u
  have agrees : RoK.Agrees (extend (P.trace p)) (P.trace p) :=
    extend_agrees (p := p) fun _ h => (RoK.OracleComp.eq_of_mem_trace h).symm
  have pair := trace_determines (F z t).1 (List.ofFn z) (F z t).2 slack m n N k u p _ agrees
  dsimp only [checkedEntry,delivered]
  unfold P at pair
  rw [pair.1,pair.2]

theorem frame_replay (budget : Guarded F N) :
    replayReport F slack m n N k cap ∘ observed obs = packed ∘ record F slack m n N k cap := by
  funext x
  rw [Function.comp_apply,replayReport,reconstruct F slack m n N k cap budget]
  rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
