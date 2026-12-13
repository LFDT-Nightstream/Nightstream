import Fresh24NativeWidths
import tests.Meta.AxiomAudit

namespace ProtogaLattice.Akita.Fresh24.NativeWire
open NightstreamFPrime.Spec.Compression.Akita.Replay

private def positive : Op → Bool
  | .fields _ n | .exts _ n => decide (0 < n)
  | _ => true

private theorem checked : (skeleton (layout24 0 0)).all positive = true := by decide +kernel

theorem groupPositive {zMax rice : Nat} {plan : Array Run} {ops : Array Op}
    (generated : script (layout24 zMax rice) plan = .ok ops) {op : Op} (present : op ∈ ops.toList) :
    positive op = true := by
  have h := List.all_eq_true.mp checked
  have erased : ops.toList.map Op.erase = skeleton (layout24 0 0) := by rw [script_erase generated]; rfl
  have mem := List.mem_map_of_mem (f := Op.erase) present
  rw [erased] at mem
  have yes := h _ mem
  cases op <;> exact yes

#audit_axioms ProtogaLattice.Akita.Fresh24.NativeWire.groupPositive
end ProtogaLattice.Akita.Fresh24.NativeWire
