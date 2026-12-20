import W22DriveStatements
import W22NativeMovesCount

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.W22.Native

open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Fresh24.W24Link (foldResult tensorResult)

noncomputable section

def tensorStateAt (state : Fin 6 → Replayer) (last : Replayer) : Option TraceStage → Replayer
  | some stage => state stage.level
  | none => last

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E]

def foldMovesAt (pub : Public) (state : Fin 6 → Replayer) (level : Fin 6) :=
  let F := fold22 level
  Replayer.foldPathIn E pub (state level) level F (foldSetup pub level) F.vars F.batch

def joinedMovesAt (pub : Public) (state : Fin 6 → Replayer) (last : Replayer) (stage : Option TraceStage) :=
  let ℓ := previousLevel stage
  foldMovesAt E pub state ℓ ++ tensorMoves E (tensorStateAt state last stage) ℓ ((fold22 ℓ).vars - 1)

variable [Fintype E] [DecidableEq E]

def TensorChecks (state : Fin 6 → Replayer) (last : Replayer) : Prop :=
  ∀ stage : Option TraceStage,
    let ℓ := previousLevel stage
    let ν := (fold22 ℓ).vars - 1
    let s := tensorStateAt state last stage
    let result := foldResult E (state ℓ) ℓ
    (tensorCheck ν (fun _ => 0) result.1 result.2).Runs
      (tensorMoves E s ℓ ν) (some (tensorResult E s ℓ))

variable {E} {pub : Public} {proof : ByteArray} {messages : Array Message}
    {full : Array Fq} {z : Array ℤ} {state : Fin 6 → Replayer} {last : Replayer}

theorem Checkpoints.tensorChecks (cp : Checkpoints E pub proof messages full z) :
    TensorChecks E (foldState pub proof messages) (lastState pub proof messages) := by
  intro stage
  let ℓ := previousLevel stage
  let result := some (foldResult E (foldState pub proof messages ℓ) ℓ)
  have step := tensor_of_checkpoints cp stage (g := .pure result) (path := []) rfl
  cases stage <;> exact step

theorem TensorChecks.join (checks : TensorChecks E state last) (stage : Option TraceStage)
    {g : Game (Option (List E × E))} {path : List Move}
    (run : g.Runs path (some (foldResult E (state (previousLevel stage)) (previousLevel stage)))) :
    let ℓ := previousLevel stage
    let ν := (fold22 ℓ).vars - 1
    let s := tensorStateAt state last stage
    (g.bind fun
      | none => .pure none
      | some (r2, v) => tensorCheck ν (fun _ => 0) r2 v).Runs
      (path ++ tensorMoves E s ℓ ν) (some (tensorResult E s ℓ)) :=
  Game.runs_bind run (checks stage)

end
end ProtogaLattice.Akita.W22.Native

#audit_axioms ProtogaLattice.Akita.W22.Native.Checkpoints.tensorChecks
#audit_axioms ProtogaLattice.Akita.W22.Native.TensorChecks.join
