import W22ByteExperiment

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Authorized.ROM

open Exec W22
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic

noncomputable section

def paddingData : W22.Data BodyCodec.E where
  opening₀ := fun _ => 0
  row₀ := Fresh24.W24Link.blank _
  commit₁ := fun _ => 0
  opening₁ := fun _ => 0
  row₁ := Fresh24.W24Link.blank _
  commit₂ := fun _ => 0
  opening₂ := fun _ => 0
  row₂ := Fresh24.W24Link.blank _
  commit₃ := fun _ => 0
  opening₃ := fun _ => 0
  row₃ := Fresh24.W24Link.blank _
  scale₃ := 0
  commit₄ := fun _ => 0
  opening₄ := fun _ => 0
  row₄ := Fresh24.W24Link.blank _
  scale₄ := 0
  commit₅ := fun _ => 0
  opening₅ := fun _ => 0
  row₅ := Fresh24.W24Link.blank _
  scale₅ := 0
  state := 0
  rowL := Fresh24.W24Link.blank _
  scaleL := 0
  partials := 0
  response := 0

def directPadding (r : Early.Registered) : W22.Public.Proof r BodyCodec.width where
  output _ := ⟨0, 0⟩
  input := 0
  data _ := {
    commitment := fun _ _ => 0
    point := 0
    value := 0
    data := paddingData
    body := 0
  }

def foldedPadding (d : K30.Joint.Deployment) : K30.Joint.Public.Proof d BodyCodec.width where
  state := {
    steps := 0
    output := fun _ => ⟨0, 0⟩
    header := fun _ => ⟨0, 0, laneInitAcc, (0, 0)⟩
  }
  data _ := (K30.Readers.Message.zero d.row, 0)

variable (d : Authorized.Setup)

def padding : Automatic.Padding (registry d) BodyCodec.width
  | a, none => directPadding ((registry d).direct a)
  | a, some v => foldedPadding (deploy (registry d) a v)

theorem padding_nonempty : Nonempty (Automatic.Padding (registry d) BodyCodec.width) :=
  ⟨padding d⟩

theorem padding_direct (a : Seed) :
    padding d a none = directPadding ((registry d).direct a) := rfl

theorem padding_folded (a : Seed) (v : Folded) :
    padding d a (some v) = foldedPadding (deploy (registry d) a v) := rfl

theorem present_none (a : Seed) (s : W22.Supply) :
    present d (padding d) a s none = directPadding ((registry d).direct a) := rfl

end
end ProtogaLattice.Akita.Automatic.Authorized.ROM

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.padding
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.padding_nonempty
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.padding_direct
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.padding_folded
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.present_none
