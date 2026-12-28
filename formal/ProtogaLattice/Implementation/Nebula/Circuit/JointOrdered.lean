import ProtogaLattice.Implementation.Nebula.Circuit.JointCommitted

/-! # DR-041. Ordered execution links over committed memory -/

namespace ProtogaLattice.Exec.Memory.Joint.Ordered

open Endpoints

def words (prior initial : Root) (count : ℕ) (terminal : Root) : List F :=
  List.ofFn prior ++ List.ofFn initial ++ [natWord count] ++ List.ofFn terminal

def link (prior initial : Root) (count : ℕ) (terminal : Root) : Root :=
  Endpoints.hash 0x50474c52414d07 (words prior initial count terminal)

def input (prior initial : Root) (offset : ℕ) (before : Root) : Root :=
  if offset = 0 then prior else link prior initial offset before

end ProtogaLattice.Exec.Memory.Joint.Ordered
