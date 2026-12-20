import W22ReplayKeyAcceptance

set_option autoImplicit false

namespace ProtogaLattice.Akita.W22.Native

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

def foldState (pub : Public) (proof : ByteArray) (messages : Array Message) (level : Fin 6) : Replayer :=
  stateBefore pub proof messages pub.ops (fusedIndex pub.layout level)

def foldSetup (pub : Public) (level : Fin 6) : Array Fq :=
  (pub.setupFor (fold22 level).setupCount).getD #[]

inductive PackingStage | first | second

def PackingStage.level : PackingStage → Fin 6 | .first => 1 | .second => 2

def PackingStage.previous : PackingStage → Fin 6 | .first => 0 | .second => 1

def PackingStage.spec : PackingStage → Key20.Level | .first => level₁ | .second => level₂

inductive TraceStage | third | fourth | fifth

def TraceStage.level : TraceStage → Fin 6 | .third => 3 | .fourth => 4 | .fifth => 5

def TraceStage.previous : TraceStage → Fin 6 | .third => 2 | .fourth => 3 | .fifth => 4

def TraceStage.spec : TraceStage → Key20.Level | .third => trace₃ | .fourth => trace₄ | .fifth => trace₅

def TraceStage.rounds (stage : TraceStage) : ℕ := (fold22 stage.previous).vars - 1

def TraceStage.tensorIndex (stage : TraceStage) : ℕ :=
  (skeleton (layout22 0 0)).findIdx (isTensorEnd stage.level stage.rounds)

end ProtogaLattice.Akita.W22.Native
