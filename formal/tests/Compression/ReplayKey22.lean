import W22ReplayKeyAcceptance

/-! # Pinned W22 opening layout, work plan and setup slices -/

namespace ProtogaLattice.Tests.ReplayKey22

open Akita.W22.Registered
open NightstreamFPrime.Spec.Compression.Akita.Replay

private def claim : Statement :=
  ⟨group.header ++ zeros 256, Array.replicate 22 Ext.zero, #[Ext.zero]⟩

private def rejected (s : Statement) : Bool :=
  match verifyProof (publicInput .empty s) .empty with
  | .verdict (.reject 0 "statement") => true
  | _ => false

#guard (publicInput .empty claim).shaped
#guard rejected { claim with point := claim.point.pop }
#guard rejected { claim with value := #[] }
#guard rejected { claim with commitment := claim.commitment.push 0 }
#guard rejected { claim with commitment := claim.commitment.set! 1 24 }
private def invalidLast := group.header ++ zeros 248 ++ le64 NightstreamFPrime.Spec.fieldModulus
#guard rejected { claim with commitment := invalidLast }
#guard !(ops.any fun op => match op with | .absorb _ .slot => true | _ => false)
#guard (script layout plan.pop).isOk == false

end ProtogaLattice.Tests.ReplayKey22
