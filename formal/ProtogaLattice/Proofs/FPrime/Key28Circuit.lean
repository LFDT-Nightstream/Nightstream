import ProtogaLattice.Implementation.FPrime.Key28Circuit

/-! # Agreement of the rank-16 circuit and its executable program -/

namespace ProtogaLattice.Exec.Circuit.Key28

open ProtogaLattice.Exec.IVC
attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1

variable {ℓz : ℕ} (X : Key28Shape ℓz)

theorem circuit_eq (inp : LaneFInput X) :
    circuit X inp = v2SamplerT27B8.fPrimeFC X (aux X) 6 v1_hk inp := rfl

set_option maxRecDepth 20000 in
theorem program_eq (inp : LaneFInput X) : program X inp = (circuit X inp).main := by
  simp only [circuit, foldStep, verifier, transcript, andThen_main, mapOut_main, gadget_main]
  rfl

end ProtogaLattice.Exec.Circuit.Key28
