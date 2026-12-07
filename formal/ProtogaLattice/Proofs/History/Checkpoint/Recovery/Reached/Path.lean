import ProtogaLattice.Proofs.History.Checkpoint.Recovery.Reached.Pair
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Opening

/-! # The forward-oracle record update along the reached history -/

namespace ProtogaLattice.Exec.IVC.CheckpointReachedPath
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointPermutation CheckpointBlockChosen
  CheckpointNestedBlock CheckpointReachedPair CheckpointBlockWork AdaptiveChildStage LaneCost
  Protocols.IVC OracleComp OracleSpec Finset Fintype
open scoped BigOperators
variable {V : Type}

def embed (c : RoK.OracleComp Block Block V) : OracleComp Mixed V :=
  simulateQ direct (lift c)

theorem embed_run (H : CheckpointSupport.Oracle) (P : Block → Block) (c : RoK.OracleComp Block Block V) :
    evalWithAnswerFn (mixedAnswers H P) (embed c) = c.run P := by
  rw [embed,evalWithAnswerFn_simulateQ]
  apply lift_value

variable (setup : KeyInput)
local notation "seed" => List.ofFn setup.seed
abbrev OpenCall := RoK.OracleComp Block Block (Option (File setup.app seed × Opening (2^19)))

noncomputable def advanceWith (record : State setup) (out : Option (File setup.app seed × Opening (2^19))) : State setup :=
  let opening := (out.map Prod.snd).getD (.inl (fun _ => 0,fun _ => 0))
  (advance (⟨setup,record⟩,opening)).2

noncomputable def step (stage : Stage setup) (call : OpenCall setup) : Stage setup :=
  stage >>= fun record => advanceWith setup record <$> embed call

theorem step_value (stage : Stage setup) (call : OpenCall setup) (p : World) :
    let opening := ((call.run p).map Prod.snd).getD (.inl (fun _ => 0,fun _ => 0))
    stateAt setup (step setup stage call) p = advance (stateAt setup stage p,opening) := by
  intro opening
  unfold stateAt
  apply congrArg (Sigma.mk setup)
  let H := Duplex.oracle ⟨p⟩ (tag setup.app seed)
  let M := mixedAnswers H p
  rw [(mixed setup.app seed p _).1,(mixed setup.app seed p stage).1]
  rw [step,evalWithAnswerFn_bind]
  exact (evalWithAnswerFn_map M (advanceWith setup (evalWithAnswerFn M stage)) (embed call)).trans
    (congrArg (advanceWith setup (evalWithAnswerFn M stage)) (embed_run H p call))

noncomputable def next (stage : Stage setup) (slack n : ℕ) (inner : Retry.Tape (Coin slack) n) : Stage setup :=
  step setup stage (CheckpointPairOpening.program setup.app seed (submit setup stage) slack n inner)

theorem next_value (stage : Stage setup) (slack n : ℕ) (inner : Retry.Tape (Coin slack) n) (p : World) :
    stateAt setup (next setup stage slack n inner) p =
      advance (stateAt setup stage p,CheckpointReachedPair.answer setup stage slack n inner p) := by
  rw [next,step_value,CheckpointPairOpening.value]
  rfl

end ProtogaLattice.Exec.IVC.CheckpointReachedPath
