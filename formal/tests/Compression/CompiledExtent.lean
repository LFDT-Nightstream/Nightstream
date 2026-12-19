import W22CompiledExtent

/-! # Occupied last rows and uncovered private columns -/

namespace ProtogaLattice.Tests.CompiledExtent
open Akita.Automatic.Compiled Exec Circuit

private def block (rows : List (Row Params.v1Modulus)) : Block Params.v1Modulus 4 :=
  ⟨1, rows⟩

private def first : Row Params.v1Modulus := ⟨.var 9, .var 9, .var 9, 0⟩
private def last : Row Params.v1Modulus := ⟨0, 0, .var 8, 0⟩

#guard checkExtent (block [first, last])
#guard checkExtent (block [first, { first with c := .var 2 }, last])
#guard !checkExtent (block [{ first with c := ⟨0, [(9, 1), (9, -1)]⟩ }, last])
#guard !checkExtent (block [{ first with c := .var 10 }, last])
#guard !checkExtent (block [])
#guard !checkExtent (block [first])
#guard !checkExtent (block [first, { first with c := 0 }, last])
#guard !checkExtent (block [first, { last with c := ⟨0, [(8, 1), (8, -1)]⟩ }])

end ProtogaLattice.Tests.CompiledExtent
