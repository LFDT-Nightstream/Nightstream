namespace NightstreamFPrime.Spec

def fieldModulus : Nat := 18446744073709551557

instance : NeZero fieldModulus := ⟨by decide⟩

abbrev F := Fin fieldModulus

def centeredMagnitude (x : F) : Nat :=
  min x.val (fieldModulus - x.val)

def normBounded (bound : Nat) (z : List F) : Prop :=
  ∀ x ∈ z, centeredMagnitude x < bound

end NightstreamFPrime.Spec
