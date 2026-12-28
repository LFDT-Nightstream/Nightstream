import ProtogaLattice.Implementation.Nebula.Circuit.Basic

/-! # DR-041. Domain-separated digests for joint memory -/

namespace ProtogaLattice.Exec.Memory.Joint

def digest (domain : ℕ) (xs : List F) : List F :=
  let iv := List.replicate Poseidon2.rate 0 ++ [natWord domain, natWord xs.length, 0, 0]
  (Transcript.absorb iv xs).take 4

end ProtogaLattice.Exec.Memory.Joint
