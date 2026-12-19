import PGLApplication

open PGLApplication ProtogaLattice.Protocols.Memory.MemoryTrace

namespace «test_fixture»

def rows1 : List TaggedRow := [
  ⟨"test", "boundary", ProtogaLattice.Exec.Circuit.Row.product ⟨0, [(1, 1)]⟩ ⟨0, [(1, 1), (0, 18446744073709551556)]⟩ ⟨0, []⟩⟩]

end «test_fixture»
