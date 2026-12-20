import W24ReplayWorkTable

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.W24Link.Timeline

open NightstreamFPrime.Spec.Compression.Akita.Replay

def count : List Duplex.Event → ℕ
  | [] => 0
  | .absorb _ :: rest => count rest
  | .squeeze _ :: rest => count rest + 1

def charge : Op → ℕ
  | .challenge .. | .work .. | .squeeze .. => 1
  | _ => 0

theorem erase_charge (op : Op) : charge op.erase = charge op := by cases op <;> rfl

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Timeline.erase_charge

end ProtogaLattice.Akita.Fresh24.W24Link.Timeline
