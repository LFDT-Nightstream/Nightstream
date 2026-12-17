import PGLApplication
import «test_fixture».families0
import «test_fixture».rows0
import «test_fixture».rows1
import «test_fixture».memories0
import «test_fixture».groups0

open PGLApplication ProtogaLattice.Protocols.Memory.MemoryTrace

namespace «test_fixture»

def circuit : Description where
  publicCount := 1
  oneColumn := 0
  families := [families0].flatten
  constraints := [rows0, rows1].flatten
  memories := [memories0].flatten
  continuity := [groups0].flatten

end «test_fixture»
