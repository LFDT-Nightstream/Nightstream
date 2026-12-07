import ProtogaLattice.Proofs.History.Extraction.Block.Search
import ProtogaLattice.Spec.Parameters.Modulus

/-!
# Block witness search on a cyclic application and a one-step v1 application
-/

namespace ProtogaLattice.Tests.BlockHistory

open Exec.Circuit BlockHistorySearch

private def tick : Block 3 1 := ⟨1, [Row.equal (Lin.var 2) (Lin.var 1 + Lin.ofConst 1),
  Row.equal (Lin.var 3) (Lin.var 2)]⟩

private def fixed : Block Params.v1Modulus 4 :=
  ⟨0,(List.finRange 4).map fun i => Row.equal (Lin.var (5+i.val)) (Lin.var (1+i.val))⟩

#guard ((search tick (fun _ => 0) (fun _ => 2) 5).map fun ws => ws.map (fun w => ((w 0).val,(w 1).val))) =
  some [(1,1),(2,2),(0,0),(1,1),(2,2)]
#guard (search tick (fun _ => 0) (fun _ => 1) 5).isNone
#guard (search fixed (fun _ => 2) (fun _ => 2) 1).isSome
#guard (search fixed (fun _ => 2) (fun _ => 3) 1).isNone

#guard (search tick (fun _ => 0) (fun _ => 1) 0).isNone
#guard (search tick (fun _ => 2) (fun _ => 2) 0).map List.length == some 0

end ProtogaLattice.Tests.BlockHistory
