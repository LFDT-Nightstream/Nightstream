import K30RomStart
import K30FreshGrid
import K30ChangeDeployment

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 420000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai

open Exec Exec.IVC Exec.Compress Math Relations Compression Compression.Verifier
open NightstreamFPrime.Spec.Compression.Akita
open scoped Matrix BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

abbrev E := Fq2 Memory.fieldModulus 2
abbrev Targets := Fin 4 → Fresh.Image
abbrev Values := Fin 4 → Fin 64 → E

def witness (c : Fin 4) : Slice := ⟨2 ^ 25 * c.val, 25⟩

def counts (c : Fin 4) : Slice := ⟨2 ^ 27 + 4 * c.val, 2⟩

def shape (c : Fin 4) : Verifier.Shape where
  blocks := 2 ^ 19
  witness := witness c
  publicCells := 0
  lookup := true
  bound := 1
  counts := counts c

variable (A : Fresh.Key)

def layout : Verifier.Params Fresh.F E where
  claims := 4
  shape := shape
  witnessVars := 29
  spanVars := 27
  lookups := 4
  laneVars := 6
  rows := 17
  rowVars := 5
  keyBlockVars := 19
  key := keyOf (lv := 6) (ℓ₁ := 19) A
  matrices := 0
  matrixForm := fun _ _ _ _ _ => 0

def verifier : VerifierData (layout A) where
  matrixPart := fun _ _ _ => 0
  columnVars := 2
  zeros := 0

def statement (V : Targets) (e : Values) : Statement (layout A) := fun c => {
  commitment := fun i j => if h : i < 17 then cells (lv := 6) (V c ⟨i,h⟩) j else 0
  publicInput := fun _ => 0
  point := List.replicate 25 0
  evalK := fun j => if h : j < 64 then e c ⟨j,h⟩ else 0
  evalA := fun _ _ => 0
}

def read (W : Table) (c : Fin 4) : Unmix.Vector :=
  sliceWitness (lv := 6) (ℓ₁ := 19) W (witness c)

def Holds (V : Targets) (W : Table) : Prop :=
  ∀ c, (negaNorm Params.v1Modulus 64).vecNorm (read W c) ≤ 1 ∧ A *ᵥ read W c = V c

def Valid (V : Targets) (e : Values) (W : Table) : Prop :=
  Relation (layout A) (statement A V e) W

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.E
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Targets
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Values
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.witness
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.counts
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.shape
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.layout
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.verifier
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.statement
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.read
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Holds
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Valid
