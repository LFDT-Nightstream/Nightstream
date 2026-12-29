import Mapped

open ProtogaLattice ProtogaLattice.Exec.Circuit

namespace JointBridge

open private sourceRows from Mapped

private def nativeForm (f : Lin Params.v1Modulus) :=
  (f.const.val, f.terms.map fun t => (t.1, t.2.val))

private def checkNative : IO Unit := do
  let some root ← IO.getEnv "CAPTURE_OUTPUT" | throw (IO.userError "missing CAPTURE_OUTPUT")
  let template ← IO.FS.Handle.mk (root ++ "/template.txt") .read
  unless sourceRows.length == 104245 do throw (IO.userError "wrong native prefix length")
  for (r, i) in sourceRows.zipIdx do
    let line := s!"({nativeForm r.a}, {nativeForm r.b}, {nativeForm r.c})"
    unless r.s.const == 0 && r.s.terms.isEmpty && line ++ "\n" == (← template.getLine) do
      throw (IO.userError s!"native row mismatch at {i}: {line}")
  IO.println s!"Lean matched {sourceRows.length} native rows against the Rust template"

#eval checkNative

end JointBridge
