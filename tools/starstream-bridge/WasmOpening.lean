import WasmProjection

open ProtogaLattice.Exec Memory Joint Joint.Endpoints Joint.Committed
open ProtogaLattice.Protocols.Memory hiding Lane
open ProtogaLattice.Protocols.Memory.Unified
open CreateHistory JointCircuit Lowering.Starstream

namespace JointBridge.Wasm

open private Lane Lane.layout Lane.capture Lane.plan boot from WasmProjection
open private program from scripts.Create.Starstream

private abbrev Ends := List Nat × List Nat

private def state (l : Layout) (words : List Nat) (j : Fin l.width) : F :=
  natWord (words.getD j.val 0)

private def toRoot (words : List F) : Root := fun i => words.getD i.val 0

private def digestLink (g : Lane) (ends : Ends) (rom : Rom (Lane.layout g).geometry) (ram : Root) :=
  let l := Lane.layout g
  let hdr := header (program (Lane.plan g)) rom
  let initial := digest JointProgram.Domain.ram.tag
    (ramWords l.geometry (image l.geometry (initialMachine (boot g))))
  let first := digest JointProgram.Domain.committed.tag
    (hdr ++ List.ofFn (toRoot initial) ++ List.ofFn (state (Lane.layout g) ends.1))
  let last := digest JointProgram.Domain.committed.tag
    (hdr ++ List.ofFn ram ++ List.ofFn (state (Lane.layout g) ends.2))
  digest JointProgram.Domain.link.tag (Ordered.words 0 (toRoot first) 1 (toRoot last))

private def checkOpening (g : Lane) (ends : Ends) (rom : Rom (Lane.layout g).geometry) (ram link : Root) : Bool :=
  let c := Lane.capture g
  decide (c.rom.toList = List.ofFn (fun i => (rom i).val) ∧
    ends.1 = (c.values.extract c.app_in.1 c.app_in.2).toList ∧
    (List.ofFn (state (Lane.layout g) ends.1)).map Fin.val = ends.1 ∧
    (List.ofFn (state (Lane.layout g) ends.2)).map Fin.val = ends.2 ∧
    List.ofFn link = List.ofFn (toRoot (digestLink g ends rom ram)))

private theorem digestLink_eq (g : Lane) (ends : Ends) (rom : Rom (Lane.layout g).geometry) (ram : Root) :
    toRoot (digestLink g ends rom ram) =
    Ordered.link 0 (commit (program (Lane.plan g)) rom
      (state (Lane.layout g) ends.1, image (Lane.layout g).geometry (initialMachine (boot g)))) 1
      (opening (program (Lane.plan g)) rom ram (state (Lane.layout g) ends.2)) := rfl

#print axioms digestLink_eq

end JointBridge.Wasm
