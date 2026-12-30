import Headers
import Payload

open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Protocols.Memory
open ProtogaLattice.Protocols.Memory.MemoryTrace Circuit

namespace JointBridge.Ports

open private Pin Equation Values gate writes fired switches encodes flags witness from BindingModel
open private headers headerSem headers_iff from Headers
open private validPayload payload payload_iff from Payload

private def pinAt (table : Array Pin) (i : Nat) : Pin :=
  table[i]?.getD (0, ⟨[], 0, .read, .always⟩)

private def pins (catalog : List MemorySpec) : Nat → Pin :=
  pinAt (rankedPorts catalog).toArray

private def region (b : Binding) (p : Pin) : Region :=
  (b.region p.1).getD ⟨0, []⟩

private def supported (b : Binding) (p : Pin) : Bool :=
  match p.2.activation with
  | .when _ => (b.region p.1).isSome && validPayload (region b p) p
  | _ => false

private def validPlan (catalog : List MemorySpec) (b : Binding) (slots : List (List Nat)) : Bool :=
  let ranks := slots.flatten
  let table := (rankedPorts catalog).toArray
  ranks.length < Params.v1Modulus &&
    ranks.mergeSort == List.range (rankedPorts catalog).length &&
    ranks.all fun i => supported b (pinAt table i)

private def PlanOk (catalog : List MemorySpec) (b : Binding) (slots : List (List Nat))
    (pin : Nat → Pin) : Prop :=
  slots.flatten.length < Params.v1Modulus ∧
  slots.flatten.Perm (List.range (rankedPorts catalog).length) ∧
  ∀ i ∈ slots.flatten, (rankedPorts catalog)[i]? = some (pin i) ∧
    (pin i).2.activation = .when (gate (pin i)) ∧
    b.region (pin i).1 = some (region b (pin i)) ∧
    validPayload (region b (pin i)) (pin i) = true

private theorem plan_ok {catalog : List MemorySpec} {b : Binding} {slots : List (List Nat)}
    (h : validPlan catalog b slots = true) : PlanOk catalog b slots (pins catalog) := by
  simp only [validPlan, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, List.all_eq_true] at h
  have perm := (List.mergeSort_perm slots.flatten (fun x y => decide (x ≤ y))).symm
  rw [h.1.2] at perm
  refine ⟨h.1.1, perm, fun i hi => ⟨?_, ?_⟩⟩
  · have lt := List.mem_range.mp (perm.mem_iff.mp hi)
    simp only [pins, pinAt, List.getElem?_toArray, List.getElem?_eq_getElem lt, Option.getD_some]
  · have ok : supported b (pins catalog i) = true := h.2 i hi
    unfold supported at ok
    split at ok <;> try contradiction
    rename_i c active
    obtain ⟨someRegion, valid⟩ := Bool.and_eq_true_iff.mp ok
    refine ⟨by rw [gate, active], ?_, valid⟩
    obtain ⟨r, hr⟩ := Option.isSome_iff_exists.mp someRegion
    simp only [region, hr, Option.getD_some]

private def slotRows (cat : List MemorySpec) (b : Binding) (pin : Nat → Pin) (j : Nat)
    (rs : List Nat) : List Equation :=
  headers cat pin j rs ++ rs.flatMap fun i => payload (region b (pin i)) j (pin i)

private def SlotSemantics (packed cat : List MemorySpec) (b : Binding) (z : Values)
    (rs : List Nat) (op : Option PortAccess) : Prop :=
  let events := rs.filterMap (rankEvent packed (witness z))
  events.length = op.isSome.toNat ∧
    ∀ e ∈ events, b.InRange e.memory e.address ∧ ∃ a, op = some a ∧ b.Binds cat e a

private def Encoded (z : Values) (slots : List (List Nat)) (ops : List (Option PortAccess)) :=
  ops.length = slots.length ∧ ∀ j < slots.length, encodes z j (ops.getD j none)

private def Aligned (packed cat : List MemorySpec) (b : Binding) (z : Values)
    (slots : List (List Nat)) (ops : List (Option PortAccess)) :=
  ∀ j rs, slots[j]? = some rs → SlotSemantics packed cat b z rs (ops.getD j none)

private theorem length_events {α β : Type} (f : α → Option β) (rs : List α) :
    (rs.filterMap f).length = (rs.filter fun i => (f i).isSome).length := by
  induction rs with
  | nil => rfl
  | cons i rs ih =>
    rw [List.filterMap_cons, List.filter_cons]
    cases f i <;> simp [ih]

private theorem event_active {p : Pin} (h : p.2.activation = .when (gate p)) (z : Values) :
    (portEvent p.1 (witness z) p.2).isSome = fired z p := by
  simp only [portEvent, h, active, witness, fired]
  split <;> simp_all [Fin.ext_iff, show 1 % Memory.fieldModulus = 1 by decide]

private theorem event_flags {p : Pin} {b : Binding} {cat : List MemorySpec} {e : Event}
    {a : PortAccess} {z : Values} (he : e ∈ portEvent p.1 (witness z) p.2)
    (bound : b.Binds cat e a) : flags cat p a := by
  simp only [portEvent, Option.mem_def] at he
  split at he
  · cases hk : p.2.portKind <;> rw [hk] at he <;> cases Option.some.inj he <;>
      exact ⟨by simpa [writes, hk] using bound.2.1, (by obtain ⟨_,_,hr,_⟩ := bound.1; exact hr)⟩
  · contradiction

private theorem aligned_events {packed cat : List MemorySpec} {b : Binding} {z : Values}
    {slots : List (List Nat)} {ops : List (Option PortAccess)}
    (len : ops.length = slots.length) (h : Aligned packed cat b z slots ops) :
    (∀ e ∈ slotEvents packed (witness z) slots, b.InRange e.memory e.address) ∧
    List.Forall₂ (b.Binds cat) (slotEvents packed (witness z) slots) (ops.filterMap id) := by
  induction slots generalizing ops with
  | nil => cases ops <;> simp_all [slotEvents]
  | cons rs slots ih =>
    cases ops with
    | nil => simp at len
    | cons op ops =>
      have here := h 0 rs rfl
      change SlotSemantics packed cat b z rs op at here
      have rest : Aligned packed cat b z slots ops := by
        intro j s hs
        exact h (j+1) s (by simpa using hs)
      obtain ⟨range, matched⟩ := ih (Nat.succ.inj len) rest
      simp only [slotEvents, List.flatMap_cons, List.filterMap_cons, id_eq]
      cases op with
      | none =>
        rw [List.length_eq_zero_iff.mp here.1]
        exact ⟨range, matched⟩
      | some a =>
        obtain ⟨e, he⟩ := List.length_eq_one_iff.mp here.1
        obtain ⟨fit, a', eq, bind⟩ := here.2 e (by rw [he]; simp)
        obtain rfl := Option.some.inj eq
        rw [he]
        exact ⟨by simpa [slotEvents] using And.intro fit range, .cons bind matched⟩

private theorem rank_eq {packed : List MemorySpec} {p : Pin} {i : Nat}
    (h : (rankedPorts packed)[i]? = some p) (z : Values) :
    rankEvent packed (witness z) i = portEvent p.1 (witness z) p.2 := by
  simp [rankEvent, h]

private theorem slot_iff {packed cat : List MemorySpec} {b : Binding} {pin : Nat → Pin}
    {slots : List (List Nat)} {z : Values} {rs : List Nat} {j : Nat} {op : Option PortAccess}
    (plan : PlanOk packed b slots pin) (mem : rs ∈ slots) (bits : switches z pin slots.flatten)
    (encoded : encodes z j op) :
    RowsHold z (slotRows cat b pin j rs) ↔ SlotSemantics packed cat b z rs op := by
  have sub := List.sublist_flatten_of_mem mem
  have inside := fun i hi => plan.2.2 i (sub.subset hi)
  have bit : switches z pin rs := fun i hi => bits i (sub.subset hi)
  have bound := sub.length_le.trans_lt plan.1
  have filter : (rs.filterMap (rankEvent packed (witness z))).length =
      (rs.filter fun i => fired z (pin i)).length := by
    rw [length_events]
    apply congrArg List.length
    apply List.filter_congr
    intro i hi
    rw [rank_eq (inside i hi).1, event_active (inside i hi).2.1]
  rw [slotRows, rowsHold_append, headers_iff encoded bound bit]
  simp only [SlotSemantics, filter, RowsHold, List.forall_mem_flatMap, List.forall_mem_filterMap]
  constructor
  · rintro ⟨header, holds⟩
    refine ⟨header.1, ?_⟩
    intro i hi e he
    obtain ⟨mapped, w, reg, shape⟩ := inside i hi
    rw [rank_eq mapped] at he
    exact (payload_iff shape (bit i hi) encoded (header.2 i hi) reg w).mp (holds i hi) e he
  · rintro ⟨count, hits⟩
    have selected : ∀ i ∈ rs, fired z (pin i) = true → ∃ a, op = some a ∧ flags cat (pin i) a := by
      intro i hi active
      rw [← event_active (inside i hi).2.1] at active
      obtain ⟨e, he⟩ := Option.isSome_iff_exists.mp active
      obtain ⟨_,a,present,bind⟩ := hits i hi e (by rw [rank_eq (inside i hi).1]; exact he)
      exact ⟨a, present, event_flags he bind⟩
    refine ⟨⟨count,selected⟩, ?_⟩
    intro i hi
    obtain ⟨mapped, w, reg, shape⟩ := inside i hi
    apply (payload_iff shape (bit i hi) encoded (selected i hi) reg w).mpr
    simpa only [rank_eq mapped, Option.mem_def] using hits i hi

end JointBridge.Ports
