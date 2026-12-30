import Binding
import BindingEquations
import PortEncoding
import Registered
import Preload

open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Protocols.Memory
open ProtogaLattice.Protocols.Memory.MemoryTrace StarstreamCircuit
open CreateHistory.JointCircuit CreateHistory.JointCircuit.Lowering
open CreateHistory.JointCircuit.Lowering.Starstream

namespace JointBridge

open private Batch.packed Batch.witnessAt oneRow pins_eq from Batch
open private smallBinding from Preload
open private physicalView from Registered
open private sourceRows checkEndpoints checkCorrespondence from Mapped
open private Ports.bindingRows Ports.Semantics Ports.binding_iff from Binding
open private Ports.Encoded Ports.validPlan Ports.aligned_events from BindingPlan
open private Ports.checkPorts Ports.ports_encoded from PortEncoding
open private Ports.verifyEquations Ports.verifyEquations_iff from BindingEquations
open private Plan program fragment portsOf satisfyingView from scripts.Create.Starstream
open private checkEquations rows_of_constraints from scripts.Create.SourceEquations
open private geometry_bounds from scripts.Create.JointRefinement
open private ordered_extract ordered_bridge from scripts.Create.JointOrderedBridge

private def bindingSuffix (slots : List (List Nat)) :=
  Ports.bindingRows Batch.packed circuit.catalog smallBinding slots

variable {l : Layout} {n : Nat} (p : Plan l n) (ρ : Nat → Nat) (slots : List (List Nat))
  (indices : Array Nat)

private def validateTemplate : Bool :=
  checkEndpoints (program p) ρ &&
  Ports.checkPorts p ρ slots &&
  Ports.validPlan Batch.packed smallBinding slots &&
  Ports.verifyEquations sourceRows (bindingSuffix slots) (program p).rows ρ indices

private theorem checkedPrefix (check : validateTemplate p ρ slots indices = true) :
    checkCorrespondence (program p) ρ indices = true := by
  simp only [validateTemplate, Ports.verifyEquations, checkEquations, List.zipIdx_append,
    List.all_append, Bool.and_eq_true] at check
  exact Bool.and_eq_true_iff.mpr ⟨check.1.1.1, check.2.1.2.1⟩

private theorem prefix_one {v : Memory.Env} (rows : Circuit.RowsHold v sourceRows) :
    v 100426 = 1 := by
  have h := rows oneRow (by
    unfold sourceRows
    exact List.mem_append_right _ (by rw [pins_eq]; exact List.mem_cons_self))
  simp [oneRow, Circuit.Row.product, Circuit.Row.holds_bilinear, Circuit.Lin.eval] at h
  exact h.symm

private theorem template_iff (check : validateTemplate p ρ slots indices = true)
    {v : Memory.Env} {ops : List (Option PortAccess)}
    (encoded : Ports.Encoded (v ∘ ρ) slots ops) :
    Memory.ConstraintsHold v (program p).rows ↔
      Circuit.RowsHold (v ∘ ρ) sourceRows ∧
      Ports.Semantics Batch.packed circuit.catalog smallBinding (v ∘ ρ) slots ops := by
  have pre := checkedPrefix p ρ slots indices check
  simp only [validateTemplate, Bool.and_eq_true] at check
  obtain ⟨⟨_,valid⟩,all⟩ := check
  rw [← Ports.binding_iff valid encoded]
  constructor
  · intro sat
    have holds := rows_of_constraints (Bool.and_eq_true_iff.mp pre).2 sat
    exact (Ports.verifyEquations_iff all (prefix_one holds)).mp sat
  · intro conditions
    exact (Ports.verifyEquations_iff all (prefix_one conditions.1)).mpr conditions

private theorem bound_of_satisfaction {data : Vector Nat l.rom} {r : Registration}
    (check : validateTemplate p ρ slots indices = true)
    (reg : registerOrdered l (fragment p) data = .ok r)
    (routing : Native.checkRouting l = true)
    (z : Memory.Env) (one : z 0 = 1) (sat : Satisfies z r) :
    let w := Batch.witnessAt ((physicalView p z).env ∘ ρ)
    Ports.Semantics Batch.packed circuit.catalog smallBinding ((physicalView p z).env ∘ ρ)
      slots (portsOf l z) ∧
    (∀ e ∈ slotEvents Batch.packed w slots, smallBinding.InRange e.memory e.address) ∧
    List.Forall₂ (smallBinding.Binds circuit.catalog) (slotEvents Batch.packed w slots)
      ((portsOf l z).filterMap id) := by
  have bounds := geometry_bounds l (ordered_extract reg).2.2.1
  have relation := (ordered_bridge reg routing one).1 sat
  have logical := satisfyingView p bounds relation.2.2.1 relation.1
  have cols : Ports.checkPorts p ρ slots = true := by
    simp only [validateTemplate, Bool.and_eq_true] at check
    exact check.1.1.2
  have encoded := Ports.ports_encoded p ρ slots z cols
  have semantics := ((template_iff p ρ slots indices check encoded).mp logical).2
  exact ⟨semantics, Ports.aligned_events encoded.1 semantics.2.2⟩

#print axioms template_iff
#print axioms bound_of_satisfaction

end JointBridge
