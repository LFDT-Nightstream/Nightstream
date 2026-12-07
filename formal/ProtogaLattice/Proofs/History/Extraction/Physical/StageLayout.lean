import ProtogaLattice.Proofs.History.Extraction.Stage.CanonicalStageWire

/-!
# Canonical bit layouts for stage records and pending outcomes
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalStageLayout

open Protocols.IVC Circuit
open FoldProjectionMachine (frame project)
open CanonicalStageWire (claim fold foldClaim hashInput hashState hashKey history listBody nat running solution stage state witness)

attribute [local instance] fact_nonSquare_v1

variable (a : Application) (seed : List UInt8)
private abbrev T := (a.lane seed).types
private abbrev Original := Claim (T a seed) (T a seed).RunningWitness

def activeFields (i : ℕ) (z0 zi : (T a seed).State) (ws : List (T a seed).Witness) : List Bool :=
  frame (frame (frame ((history a seed).encode ws) ((state a seed).encode zi))
    ((state a seed).encode z0)) (nat.encode i)

theorem stage_fold (c : Original a seed) (i : ℕ) (z0 zi : (T a seed).State)
    (ws : List (T a seed).Witness) (f : FoldClaim (T a seed)) :
    (stage a seed).encode (c, .fold i z0 zi ws f) =
      frame (frame (false :: activeFields a seed i z0 zi ws) ((claim a seed).encode c))
        ((fold a seed).encode (some f)) := rfl

theorem fold_none : (fold a seed).encode none = [false] := rfl

theorem stage_history (c : Original a seed) (ws : List (T a seed).Witness) :
    (stage a seed).encode (c, .done (.history ws)) =
      frame (frame (true :: false :: (history a seed).encode ws) ((claim a seed).encode c))
        [false] := by
  exact congrArg₂ frame (CanonicalStageWire.metadata_encode_done a seed c (.history ws)) (fold_none a seed)

theorem stage_collision (c : Original a seed) (left right : HashInput (T a seed)) :
    (stage a seed).encode (c, .done (.collision left right)) =
      frame (frame (true :: true :: false ::
        frame ((hashInput a seed).encode right) ((hashInput a seed).encode left))
        ((claim a seed).encode c)) [false] := by
  exact congrArg₂ frame (CanonicalStageWire.metadata_encode_done a seed c (.collision left right)) (fold_none a seed)

theorem stage_broken (c : Original a seed) (b : (T a seed).Break) :
    (stage a seed).encode (c, .done (.broken b)) =
      frame (frame (true :: true :: true :: (solution a seed).encode b) ((claim a seed).encode c))
        [false] := by
  exact congrArg₂ frame (CanonicalStageWire.metadata_encode_done a seed c (.broken b)) (fold_none a seed)

theorem fold_some (f : FoldClaim (T a seed)) :
    (fold a seed).encode (some f) = true :: (foldClaim a seed).encode f := rfl

theorem claim_encode (c : Original a seed) :
    (claim a seed).encode c =
      frame (frame (frame
        (seedBits (CompilerModel.optionalBytes (a.lane seed).clearProofBytes c.proof))
        ((state a seed).encode c.zn)) ((state a seed).encode c.z0)) (nat.encode c.steps) := rfl

theorem history_nil : (history a seed).encode [] = [false] := rfl

theorem history_cons (w : (T a seed).Witness) (ws : List (T a seed).Witness) :
    (history a seed).encode (w :: ws) =
      frame (List.replicate (ws.length + 1) true)
        (frame ((witness a seed).encode w) (listBody (witness a seed) ws)) := rfl

theorem hashInput_setIteration (h : HashInput (T a seed)) (i : ℕ) :
    (hashInput a seed).encode { h with iteration := i } =
      frame (frame (hashState a seed h) (nat.encode i)) (hashKey a seed h) := by
  rw [CanonicalStageWire.hashInput_encode]
  rfl

def clearFields (f : FoldClaim (T a seed)) : FinalProof (T a seed) (T a seed).RunningWitness :=
  ⟨f.running, f.fresh, f.proof, f.witness⟩

theorem foldClaim_encode (f : FoldClaim (T a seed)) :
    (foldClaim a seed).encode f =
      frame (frame ((running a seed).encode f.folded)
        (seedBits ((a.lane seed).clearProofBytes (clearFields a seed f)))) (nat.encode f.folds) := by
  exact CanonicalStageWire.foldClaim_payload a seed f

theorem foldClaim_prior (f : FoldClaim (T a seed)) :
    (StageProjection.unframe ((foldClaim a seed).encode f)).map (project ∘ Prod.fst) =
      some (seedBits ((a.lane seed).clearProofBytes (clearFields a seed f))) := by
  have readPrior (folded clear counter : List Bool) :
      (StageProjection.unframe (frame (frame folded clear) counter)).map (project ∘ Prod.fst) =
        some clear := by
    rw [StageProjection.unframe_frame]
    exact congrArg some (FoldProjectionMachine.project_frame folded clear)
  exact (congrArg (fun bits => (StageProjection.unframe bits).map (project ∘ Prod.fst))
    (foldClaim_encode a seed f)).trans
      (readPrior ((running a seed).encode f.folded)
        (seedBits ((a.lane seed).clearProofBytes (clearFields a seed f))) (nat.encode f.folds))

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalStageLayout
