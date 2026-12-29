import ProtogaLattice.Compression.Akita.Algebra

namespace ProtogaLattice.Compression.Akita.AjtaiSetupV1

def keptWords (words : List Nat) : List Nat :=
  words.filter (· < fieldModulus)

def keptCoefficientNat (words : List Nat) (lane : Nat) : Nat :=
  (keptWords words).getD lane 0

theorem keptCoefficientNat_of_kept (words : List Nat) (lane : Nat)
    (inside : lane < (keptWords words).length) :
    keptCoefficientNat words lane = (keptWords words)[lane] := by
  rw [keptCoefficientNat, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem inside,
    Option.getD_some]

theorem keptCoefficientNat_fallback (words : List Nat) (lane : Nat)
    (outside : (keptWords words).length ≤ lane) :
    keptCoefficientNat words lane = 0 := by
  rw [keptCoefficientNat, List.getD_eq_getElem?_getD, List.getElem?_eq_none outside,
    Option.getD_none]

theorem keptCoefficientNat_lt (words : List Nat) (lane : Nat) :
    keptCoefficientNat words lane < fieldModulus := by
  rcases Nat.lt_or_ge lane (keptWords words).length with inside | outside
  · rw [keptCoefficientNat_of_kept words lane inside]
    exact of_decide_eq_true (List.mem_filter.mp (List.getElem_mem inside)).2
  · rw [keptCoefficientNat_fallback words lane outside]
    decide

end ProtogaLattice.Compression.Akita.AjtaiSetupV1
