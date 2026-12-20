import K30ChangeOpeningLinks
import K30ChangeReadLayout

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1


open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
attribute [local instance] fieldAlgebra K30.quadratic

noncomputable section

open K30V29W29
open NightstreamFPrime.Spec.Compression.Lib (mle)
open Fresh24.W24Link.CanonicalData (unpack)

abbrev Requests := Fin 3 → OpeningRequest
abbrev LastT := Fin 8 → Rq 64
abbrev LastE := Rq 64
abbrev Response := Key30.terminal.Source

def profile (g : Fin 3) : CompressedProfile.Profile :=
  let profiles := (CompressedProfile.catalog.lookup row).getD (CompressedProfile.key30,CompressedProfile.key30)
  ![CompressedProfile.key30,profiles.1,profiles.2] g

def rootCommitment (req : Requests) (g : Fin 3) : (root.shape g).Payload := by
  let words := (CompressedProfile.read (profile g) (req g).commitment).getD 0
  match g with
  | ⟨0,_⟩ => exact rings words
  | ⟨1,_⟩ => exact rings words
  | ⟨2,_⟩ => exact rings words

def rootRow (req : Requests) (g : Fin 3) : Readers.Packed E (root.opening g) :=
  unpack ((req g).point, (req g).value)

def drawE (answers : Replies) (k : ℕ) : E :=
  sample (Coord → Replay.CodeSlot E) E (Extract.view (answers k))

def coords (answers : Replies) (k n : ℕ) : List E :=
  List.ofFn fun i : Fin n => drawE answers (k + i.val)

def drawBatch (answers : Replies) (k n : ℕ) : Fin n → E :=
  sample (Coord → Replay.CodeSlot E) (Fin n → E) (Extract.view (answers k))

def scalarAt (raw : Written) (k : ℕ) (name : String) : E :=
  let frame := raw.atStage k
  let values := (frame.exts.lookup name).getD #[]
  (values.getD 0 Replay.Ext.zero).into

def packedAt (raw : Written) (answers : Replies) (k n : ℕ) (name : String)
    {S : Shape} (O : OpeningShape S) : Readers.Packed E O :=
  unpack (coords answers k n, scalarAt raw (k+n) name)

def tensorPoint (answers : Replies) (k n : ℕ) : List E := coords answers (k+1) n

def tensorScale (answers : Replies) (k n : ℕ) : E :=
  mle (tensorPoint answers k n) (tensorWeight (coords answers (k-n) n) (drawE answers k))

def tensorAt (raw : Written) (answers : Replies) (k n : ℕ) (S : Shape) : Readers.Tensor E S × E :=
  (unpack (tensorPoint answers k n, scalarAt raw (k+1+n) "tensor.final_claims"),
    tensorScale answers k n)

def foldRow (raw : Written) (answers : Replies) (i : Fin 5) :
    cond (decide (Readers.traceFrom .v29w29 ≤ i.val + 2))
      (Readers.Tensor E (Readers.level .v29w29 i).shape × E)
      (Readers.Packed E (Readers.level .v29w29 i).opening) := by
  match i with
  | ⟨0,_⟩ => exact packedAt raw answers 283 25 "witness_evaluation" level₂.opening
  | ⟨1,_⟩ => exact tensorAt raw answers 358 21 level₃.shape
  | ⟨2,_⟩ => exact tensorAt raw answers 446 18 level₄.shape
  | ⟨3,_⟩ => exact tensorAt raw answers 528 17 level₅.shape
  | ⟨4,_⟩ => exact tensorAt raw answers 623 16 level₆.shape

def terminalT (raw : Written) (lastT : LastT) (i : Fin 5) (j : Fin 8) : Rq 64 :=
  if i.val < 4 then Replay.ringOf 64 (raw.atStage 641).fields (8*i.val+j.val) else lastT j

def terminalE (raw : Written) (lastE : LastE) (i : Fin 5) : Rq 64 :=
  if i.val < 4 then Replay.ringOf 64 (raw.atStage 734).fields i.val else lastE

end

end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.profile
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.rootCommitment
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.rootRow
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.drawE
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.coords
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.drawBatch
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.scalarAt
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.packedAt
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.tensorPoint
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.tensorScale
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.tensorAt
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.foldRow
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.terminalT
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.terminalE
