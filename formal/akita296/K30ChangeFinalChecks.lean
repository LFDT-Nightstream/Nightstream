import K30ChangeOpeningLinks

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 260000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open scoped BigOperators
open CompressedArgument
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

noncomputable section

def terminalIndex : Fin Key30.terminal.blocks ↪ Coord := Fin.castLEEmb (by decide)

abbrev Challenge := Fin Key30.terminal.blocks → Rq Key30.terminal.innerDegree

def FinalChecks (s : Supply) (m : Msg) (answers : Replies) (c : Challenge) : Prop :=
  answers 734 none ∈ workZeros (Replay.CodeSlot E) (foldWorkBits 5 (setBits true 64)) ∧
  (∀ i, Replay.CodeSlot.kept64 (answers 734 (some (terminalIndex i))) = some (c i)) ∧
  (m.terminalStatement (supply .v29w29 s)).Accepts m.partials c m.response ∧
  vecNormSq m.response ≤ Key30.normTerminal.limit

end
end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.FinalChecks
