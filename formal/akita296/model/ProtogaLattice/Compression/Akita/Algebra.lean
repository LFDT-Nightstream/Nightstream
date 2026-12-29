import ProtogaLattice.Spec.Parameters.Modulus

namespace ProtogaLattice.Compression.Akita

abbrev fieldModulus := Params.v1Modulus

abbrev F := Fin fieldModulus

def centeredMagnitude (x : F) : Nat :=
  min x.val (fieldModulus - x.val)

def normBounded (bound : Nat) (z : List F) : Prop :=
  ∀ x ∈ z, centeredMagnitude x < bound

end ProtogaLattice.Compression.Akita
