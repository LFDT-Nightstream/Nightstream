import Binding

open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Protocols.Memory
open ProtogaLattice.Protocols.Memory.MemoryTrace Circuit

namespace JointBridge.Ports

open private Pin Values gate switches dataFits encodes witness from BindingModel
open private validPayload from Payload
open private pins pinAt region validPlan plan_ok rank_eq SlotSemantics Encoded Aligned
  length_events from BindingPlan
open private bindingRows binding_complete from Binding

private abbrev PriorWord := Nat → Nat → Address → Fin (2^32)

private def eventAccess (cat : List MemorySpec) (b : Binding) (prior : PriorWord) (j : Nat)
    (e : Event) : PortAccess :=
  let ram := isRam cat e.memory
  let addr := ((b.region e.memory).getD ⟨0, []⟩).addr e.address
  match e with
  | .read _ _ v => ⟨false, ram, addr, v.toNat, v.toNat⟩
  | .write m a v old =>
    ⟨true, ram, addr, (old.map Int.toNat).getD (prior j m a).val, v.toNat⟩

private def honestOps (packed cat : List MemorySpec) (b : Binding) (z : Values)
    (slots : List (List Nat)) (prior : PriorWord) : List (Option PortAccess) :=
  slots.zipIdx.map fun (rs, j) =>
    (rs.filterMap (rankEvent packed (witness z))).head?.map (eventAccess cat b prior j)

variable {packed cat : List MemorySpec} {b : Binding} {z : Values}
  {slots : List (List Nat)} {prior : PriorWord}

private theorem eventAccess_binds {e : Event} {i j : Nat}
    (hit : rankEvent packed (witness z) i = some e)
    (range : b.InRange e.memory e.address) :
    b.Binds cat e (eventAccess cat b prior j e) := by
  obtain ⟨⟨m,addr,val,kind,activation⟩, _, he⟩ := Option.bind_eq_some_iff.mp hit
  simp only [portEvent] at he
  split at he
  · obtain ⟨r,hr,_⟩ := range
    rcases kind with _ | (_ | old) <;> cases Option.some.inj he <;>
      change b.region m = some r at hr <;>
      simp [Binding.Binds, Binding.At, eventAccess, Event.memory, Event.address, hr, witness]
  · contradiction

private theorem honest_at {j : Nat} {rs : List Nat} (atSlot : slots[j]? = some rs) :
    (honestOps packed cat b z slots prior).getD j none =
      (rs.filterMap (rankEvent packed (witness z))).head?.map (eventAccess cat b prior j) := by
  simp [honestOps, List.getD_eq_getElem?_getD, List.getElem?_zipIdx, atSlot]

private theorem honest_aligned (order : SlotOrder packed (witness z) slots)
    (range : ∀ e ∈ slotEvents packed (witness z) slots, b.InRange e.memory e.address) :
    Aligned packed cat b z slots (honestOps packed cat b z slots prior) := by
  intro j rs atSlot
  have mem := List.mem_iff_getElem?.mpr ⟨j, atSlot⟩
  have single := order.single rs mem
  rw [← length_events] at single
  rw [honest_at atSlot]
  unfold SlotSemantics
  cases h : rs.filterMap (rankEvent packed (witness z)) with
  | nil => simp
  | cons e es =>
    rw [h, List.length_cons] at single
    obtain rfl : es = [] := List.length_eq_zero_iff.mp (by omega)
    have hit : e ∈ rs.filterMap (rankEvent packed (witness z)) := by simp [h]
    have fit := range e (List.mem_flatMap.mpr ⟨rs, mem, hit⟩)
    obtain ⟨i,_,he⟩ := List.mem_filterMap.mp hit
    exact ⟨rfl, fun x hx => by
      obtain rfl := List.mem_singleton.mp hx
      exact ⟨fit, _, rfl, eventAccess_binds he fit⟩⟩

private theorem honest_complete (plan : validPlan packed b slots = true)
    (order : SlotOrder packed (witness z) slots)
    (bits : switches z (pins packed) slots.flatten)
    (range : ∀ e ∈ slotEvents packed (witness z) slots, b.InRange e.memory e.address)
    (encoded : Encoded z slots (honestOps packed cat b z slots prior)) :
    RowsHold z (bindingRows packed cat b slots) :=
  binding_complete plan encoded ⟨bits, order, honest_aligned order range⟩

private def wordsFit : Event → Prop
  | .read _ _ v => v < 2^32
  | .write _ _ v old => v < 2^32 ∧ ∀ u ∈ old, u < 2^32

private theorem eventAccess_fits (plan : validPlan packed b slots = true)
    {e : Event} {i j : Nat} (hi : i ∈ slots.flatten)
    (hit : rankEvent packed (witness z) i = some e)
    (range : b.InRange e.memory e.address) (words : wordsFit e) :
    dataFits (eventAccess cat b prior j e) := by
  obtain ⟨mapped,_,reg,valid⟩ := (plan_ok plan).2.2 i hi
  rw [rank_eq mapped, portEvent] at hit
  have mem : e.memory = (pins packed i).1 := by
    split at hit
    · cases hk : (pins packed i).2.portKind <;> rw [hk] at hit <;>
        cases Option.some.inj hit <;> rfl
    · contradiction
  rw [← mem] at reg
  obtain ⟨r,hr,fit⟩ := range
  rw [hr] at reg
  obtain rfl := Option.some.inj reg
  have small := (of_decide_eq_true valid).2.2.2
  have addr := (Nat.add_lt_add_left (packParts_lt fit) _).trans_le small
  rcases e with ⟨m,a,v⟩ | ⟨m,a,v,_ | old⟩ <;>
    simp [Event.memory, Event.address, wordsFit] at hr addr words <;>
    simp [eventAccess, dataFits, Event.memory, Event.address, Region.addr, hr, addr] <;> omega

private def fieldAt (a : OpSlot) (k : Nat) : Memory.F :=
  Memory.bitWord <|
    if k = 0 then a.pad
    else if k = 1 then a.isWrite
    else if k = 2 then a.isRam
    else if k < 16 then a.addr.testBit (k - 3)
    else if k < 48 then a.vr.testBit (k - 16)
    else a.vw.testBit (k - 48)

private def writeOps (z : Values) (ops : List (Option PortAccess)) : Values := fun c =>
  if c / 112 < ops.length ∧ c % 112 < 80 then
    fieldAt (Memory.Joint.publicSlot (ops.getD (c / 112) none)) (c % 112)
  else z c

private theorem writeOps_encodes (ops : List (Option PortAccess)) {j : Nat}
    (lt : j < ops.length) (fits : ∀ a ∈ ops.getD j none, dataFits a) :
    encodes (writeOps z ops) j (ops.getD j none) := by
  have field (k : Nat) (h : k < 80) : writeOps z ops (112*j+k) =
      fieldAt (Memory.Joint.publicSlot (ops.getD j none)) k := by
    simp [writeOps, show (112*j+k) / 112 = j by omega, show (112*j+k) % 112 = k by omega, lt, h]
  refine ⟨field 0 (by decide), field 1 (by decide), field 2 (by decide),
    fun k => ?_, fun k => ?_, fun k => ?_, fits⟩
  all_goals
    rw [Nat.add_assoc, field _ (by omega)]
    simp [fieldAt, Memory.natBits]
    split_ifs <;> first | rfl | omega

private theorem encode_honest (plan : validPlan packed b slots = true)
    (range : ∀ e ∈ slotEvents packed (witness z) slots, b.InRange e.memory e.address)
    (words : ∀ e ∈ slotEvents packed (witness z) slots, wordsFit e) :
    let ops := honestOps packed cat b z slots prior
    Encoded (writeOps z ops) slots ops := by
  intro ops
  have len : ops.length = slots.length := by simp [ops, honestOps]
  refine ⟨len, fun j hj => writeOps_encodes ops (by omega) ?_⟩
  unfold ops
  rw [honest_at (List.getElem?_eq_getElem hj)]
  intro a ha
  obtain ⟨e,head,rfl⟩ := Option.map_eq_some_iff.mp ha
  have hit := List.mem_of_mem_head? head
  have mem := List.getElem_mem hj
  have he : e ∈ slotEvents packed (witness z) slots :=
    List.mem_flatMap.mpr ⟨_, mem, hit⟩
  obtain ⟨i,hi,rank⟩ := List.mem_filterMap.mp hit
  exact eventAccess_fits plan ((List.sublist_flatten_of_mem mem).subset hi) rank
    (range e he) (words e he)

private abbrev outsideOps (n c : Nat) := ¬ (c / 112 < n ∧ c % 112 < 80)

private def separate (n : Nat) (p : Pin) :=
  outsideOps n (gate p) ∧ outsideOps n p.2.valueColumn ∧
    (∀ c ∈ p.2.addressColumns, outsideOps n c) ∧
    (∀ c, p.2.portKind = .write (some c) → outsideOps n c)

private def checkSeparate (packed : List MemorySpec) (slots : List (List Nat)) : Bool :=
  let table := (rankedPorts packed).toArray
  let outside := fun c => decide (outsideOps slots.length c)
  slots.flatten.all fun i =>
    let p := pinAt table i
    outside (gate p) && outside p.2.valueColumn && p.2.addressColumns.all outside &&
      match p.2.portKind with
      | .write (some c) => outside c
      | _ => true

private theorem separate_of_check (h : checkSeparate packed slots = true) :
    ∀ i ∈ slots.flatten, separate slots.length (pins packed i) := by
  intro i hi
  have ok := List.all_eq_true.mp h i hi
  simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at ok
  refine ⟨ok.1.1.1, ok.1.1.2, ok.1.2, fun c hc => ?_⟩
  unfold pins at hc
  simpa only [hc, decide_eq_true_eq] using ok.2

private theorem rankEvent_eq (plan : validPlan packed b slots = true) {z' : Values}
    (apart : ∀ i ∈ slots.flatten, separate slots.length (pins packed i))
    (same : ∀ c, outsideOps slots.length c → z' c = z c) :
    rankEvent packed (witness z') = rankEvent packed (witness z) := by
  have entry (c : Nat) (h : outsideOps slots.length c) : witness z' c = witness z c := by
    simp only [witness, same c h]
  funext i
  by_cases hi : i ∈ slots.flatten
  · obtain ⟨mapped,act,_⟩ := (plan_ok plan).2.2 i hi
    obtain ⟨g,v,addr,old⟩ := apart i hi
    have addresses : (pins packed i).2.addressColumns.map (witness z') =
        (pins packed i).2.addressColumns.map (witness z) :=
      List.map_congr_left fun c hc => entry c (addr c hc)
    rw [rank_eq mapped, rank_eq mapped, portEvent, portEvent]
    simp only [act, active, entry _ g, entry _ v, addresses]
    cases hk : (pins packed i).2.portKind with
    | read => rfl
    | write prior =>
      have prev : prior.map (witness z') = prior.map (witness z) :=
        Option.map_congr fun c hc => entry c (old c (hk.trans (congrArg PortKind.write hc)))
      simp only [prev]
  · rw [(plan_ok plan).2.1.mem_iff, List.mem_range] at hi
    simp only [rankEvent, List.getElem?_eq_none (Nat.le_of_not_gt hi), Option.bind_none]

private theorem honest_extension (plan : validPlan packed b slots = true)
    (order : SlotOrder packed (witness z) slots)
    (bits : switches z (pins packed) slots.flatten)
    (range : ∀ e ∈ slotEvents packed (witness z) slots, b.InRange e.memory e.address)
    (words : ∀ e ∈ slotEvents packed (witness z) slots, wordsFit e)
    (distinct : checkSeparate packed slots = true)
    (prior : PriorWord) :
    ∃ z', (∀ c, outsideOps slots.length c → z' c = z c) ∧
      rankEvent packed (witness z') = rankEvent packed (witness z) ∧
      Encoded z' slots (honestOps packed cat b z slots prior) ∧
      RowsHold z' (bindingRows packed cat b slots) := by
  have apart := separate_of_check distinct
  let ops := honestOps packed cat b z slots prior
  let z' := writeOps z ops
  have encoded : Encoded z' slots ops := encode_honest plan range words
  have same : ∀ c, outsideOps slots.length c → z' c = z c := by
    intro c hc
    simp only [z', writeOps, encoded.1, ite_eq_right hc]
  have events := rankEvent_eq plan apart same
  refine ⟨z', same, events, encoded, binding_complete plan encoded ⟨?_, ?_, ?_⟩⟩
  · intro i hi
    rw [same _ (apart i hi).1]
    exact bits i hi
  · exact ⟨order.names, by rw [events]; exact order.single, by rw [events]; exact order.order⟩
  · intro j rs h
    unfold SlotSemantics
    rw [events]
    exact honest_aligned order range j rs h

#print axioms honest_extension
#print axioms encode_honest
#print axioms honest_aligned
#print axioms honest_complete

end JointBridge.Ports
