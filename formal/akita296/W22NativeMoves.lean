import W22NativePacking
import W24ReplayFoldTensor

set_option autoImplicit false

namespace ProtogaLattice.Akita.W22.Native

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

noncomputable section

def previousLevel : Option TraceStage → Fin 6
  | some stage => stage.previous
  | none => 5

def tensorEndIndex (pub : Public) : Option TraceStage → ℕ
  | some stage => fusedIndex pub.layout stage.level
  | none => pub.ops.size - 1

abbrev tensorMoves (E : Type) [Field E] [Algebra Zq E] [Degree2 E] := Fresh24.W24Link.tensorMoves E

variable (pub : Public) (proof : ByteArray) (messages : Array Message)

def tensorState (stage : Option TraceStage) :=
  stateBefore pub proof messages pub.ops (tensorEndIndex pub stage)

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E]

def foldMoves (level : Fin 6) :=
  let F := fold22 level
  foldPathIn E pub (foldState pub proof messages level) level F (foldSetup pub level) F.vars F.batch

def rootMoves := foldMoves pub proof messages E 0

def joinedMoves (stage : Option TraceStage) :=
  let ℓ := previousLevel stage
  foldMoves pub proof messages E ℓ ++ tensorMoves E
    (tensorState pub proof messages stage) ℓ ((fold22 ℓ).vars - 1)

end
end ProtogaLattice.Akita.W22.Native
