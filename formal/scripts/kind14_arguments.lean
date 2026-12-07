import ProtogaLattice.Implementation.IVC.Verifier.ClearFile.Arguments
open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.IVC
open AdaptiveFoldGame Kind14Arguments

private def oneLane : Arguments :=
  ⟨⟨1,1,fun _ => []⟩,[.lane],0,List.replicate 4 0,List.replicate 4 0,none⟩

private def accepts (args : Arguments) (seedByte : UInt8) : Bool := Id.run do
  let some s := decode (encoding.encode args) | return false
  let key := s.key (fun _ => seedByte)
  return (Kind14Verifier.verifyV1 key s.steps s.start s.finish s.file).isSome

def main : IO Unit := do
  for z in ([0,1,255] : List UInt8) do
    unless accepts oneLane z do throw (IO.userError "valid one-lane zero-step request")
    for v in [{oneLane with spans := []}, {oneLane with steps := 1}, {oneLane with finish := []},
        {oneLane with start := [],finish := []}, {oneLane with file := some []},
        {oneLane with block := ⟨1,1,fun _ => [(0,10,1)]⟩},
        {oneLane with block := ⟨1,1,fun _ => [(0,1,1),(0,1,1)]⟩},
        {oneLane with block := ⟨1,1,fun _ => [(0,1,0)]⟩}] do
      if accepts v z then throw (IO.userError "malformed request accepted")
  unless (decode ((encoding.encode oneLane) ++ [true])).isNone do throw (IO.userError "trailing bit")
  IO.println "kind-14 argument checks passed"
