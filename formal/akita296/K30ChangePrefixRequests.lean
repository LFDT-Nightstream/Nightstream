import K30ChangeFile
import ProtogaLattice.Implementation.Compression.Akita.Registered.Replay

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument CompressedTranscript
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

noncomputable section

variable (d : Deployment) {ends : Ends} (key : CompressedTranscript.Key) (f : File ends)

def requests : Fin 3 → OpeningRequest :=
  f.requests (statements ends) d.room d.seed d.block d.spans d.plan.setup rfl rfl key

theorem request_eq (row : f.row = (29, 29)) :
    requests d key f = RegisteredReplay.requests key f := by
  let ns := CompressedPrefix.Statement.steps ∘ statements ends
  let span := tableSpan (List.ofFn ns)
  let opening := fun n => f.arg.openings key.commitment.2.val
    (Compression.Algebra.rowPoint 5 f.draws.omega) (List.ofFn f.draws.rho)
    (List.ofFn f.draws.zeta) f.draws.column span n
  change opening ((RegisteredLayout.widths (List.ofFn d.steps)).2 - span - 2) =
    opening (f.row.2 - span - 2)
  rw [d.selected.widths, row]
  rfl

theorem native_requests {key : CompressedTranscript.Key} {f : File ends} {bs : Bytes}
    (ok : native d key ends bs = some f) :
    requests d key f = RegisteredReplay.requests key f :=
  request_eq d key f (canonical ok).2.1

end
end ProtogaLattice.Akita.K30.Change.Wire

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.request_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.native_requests
