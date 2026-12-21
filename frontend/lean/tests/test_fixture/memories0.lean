import PGLApplication

open PGLApplication ProtogaLattice.Protocols.Memory.MemoryTrace

namespace «test_fixture»

def memories0 : List (String × MemorySpec) := [
  ("77", ⟨0, .ram, [⟨[0], 2, .write (some 1), .«unless» 4⟩]⟩)]

end «test_fixture»
