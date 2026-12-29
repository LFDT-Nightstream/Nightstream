import BindingPlan
import Inversions

open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Protocols.Memory
open ProtogaLattice.Protocols.Memory.MemoryTrace Circuit

namespace JointBridge.Ports

open private Pin Equation Values gate switches witness from BindingModel
open private activationRows activationRows_iff from Headers
open private Ordered inversionRows inversions_iff from Inversions
open private pins pinAt validPlan PlanOk plan_ok slotRows SlotSemantics Encoded Aligned
  slot_iff length_events from BindingPlan

private def bindingRows (packed cat : List MemorySpec) (b : Binding) (slots : List (List Nat)) :=
  let pin := pinAt (rankedPorts packed).toArray
  activationRows pin slots.flatten ++
    slots.zipIdx.flatMap (fun t => slotRows cat b pin t.2 t.1) ++ inversionRows pin slots

private def Semantics (packed cat : List MemorySpec) (b : Binding) (z : Values)
    (slots : List (List Nat)) (ops : List (Option PortAccess)) :=
  switches z (pins packed) slots.flatten ∧ SlotOrder packed (witness z) slots ∧
    Aligned packed cat b z slots ops

variable {packed cat : List MemorySpec} {b : Binding} {slots : List (List Nat)}
  {ops : List (Option PortAccess)} {z : Values}

private theorem binding_iff (plan : validPlan packed b slots = true)
    (encoded : Encoded z slots ops) :
    RowsHold z (bindingRows packed cat b slots) ↔ Semantics packed cat b z slots ops := by
  obtain ⟨bound,names,ports⟩ := plan_ok plan
  have valid := plan_ok plan
  rw [bindingRows, ← pins, rowsHold_append, rowsHold_append, activationRows_iff]
  rw [and_assoc]
  refine and_congr_right fun bits => ?_
  have order := inversions_iff bits bound (cat := packed)
    (fun i hi => ⟨(ports i hi).1, (ports i hi).2.1⟩)
  rw [order]
  have slots_iff : RowsHold z (slots.zipIdx.flatMap
      (fun t => slotRows cat b (pins packed) t.2 t.1)) ↔ Aligned packed cat b z slots ops := by
    constructor
    · intro sat j rs hr
      have mem := List.mem_iff_getElem?.mpr ⟨j, hr⟩
      have enc := encoded.2 j (List.getElem?_eq_some_iff.mp hr).choose
      apply (slot_iff valid mem bits enc).mp
      intro row h
      exact sat row (List.mem_flatMap.mpr ⟨(rs,j), List.mem_zipIdx_iff_getElem?.mpr hr, h⟩)
    · intro good row h
      obtain ⟨⟨rs,j⟩, m, hit⟩ := List.mem_flatMap.mp h
      have hr : slots[j]? = some rs := List.mem_zipIdx_iff_getElem?.mp m
      have mem := List.mem_iff_getElem?.mpr ⟨j, hr⟩
      have enc := encoded.2 j (List.getElem?_eq_some_iff.mp hr).choose
      exact (slot_iff valid mem bits enc).mpr (good j rs hr) row hit
  rw [slots_iff]
  constructor
  · rintro ⟨localSlots, ordered⟩
    refine ⟨⟨names, ?_, ordered⟩, localSlots⟩
    intro rs mem
    obtain ⟨j, atIndex⟩ := List.mem_iff_getElem?.mp mem
    rw [← length_events, (localSlots j rs atIndex).1]
    exact Bool.toNat_le _
  · exact fun h => ⟨h.2, h.1.order⟩

private theorem binding_complete (plan : validPlan packed b slots = true)
    (encoded : Encoded z slots ops) (honest : Semantics packed cat b z slots ops) :
    RowsHold z (bindingRows packed cat b slots) :=
  (binding_iff plan encoded).mpr honest

#print axioms binding_iff
#print axioms binding_complete

end JointBridge.Ports
