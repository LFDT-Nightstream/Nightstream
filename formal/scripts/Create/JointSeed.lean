import scripts.Create.JointReady

namespace CreateHistory.JointCircuit.Lowering

open private Ready Wired Routable limit from scripts.Create.JointReady
open ProtogaLattice.Exec Circuit Memory
open ProtogaLattice.Protocols.Memory Unified
open Fin.CommRing
open private Bits accesses ramForms StateRelation rootWords boundaryHash srcForms dstForms records
  evalAll from scripts.Create.JointLoweringProof
open private readBits value opStart finStart machine StateStep same_state rom_size init_words
  final_words slot_records memoryWords endpoint_eq from scripts.Create.JointRefinement

local notation "K" => ZMod fieldModulus

private def Fill (a b : ℕ) (P : Memory.Env → Prop) : Prop :=
  a ≤ b ∧ ∃ u : Memory.Env, ∀ z : Memory.Env,
    (∀ i, a ≤ i → i < b → z i = u i) → P z

private theorem Fill.join {a b c : ℕ} {P Q : Memory.Env → Prop}
    (left : Fill a b P) (right : Fill b c Q) : Fill a c (fun z => P z ∧ Q z) := by
  obtain ⟨ab,u,hu⟩ := left
  obtain ⟨bc,v,hv⟩ := right
  refine ⟨ab.trans bc,fun i => if i < b then u i else v i,fun z read => ⟨hu z ?_,hv z ?_⟩⟩
  · intro i lo hi
    simp only [read i lo (hi.trans_le bc),ite_eq_left hi]
  · intro i lo hi
    simp only [read i (ab.trans lo) hi,ite_eq_right (Nat.not_lt.mpr lo)]

private theorem Fill.implies {a b : ℕ} {P Q : Memory.Env → Prop} (f : Fill a b P)
    (h : ∀ z, P z → Q z) : Fill a b Q := by
  obtain ⟨ab,u,hu⟩ := f
  exact ⟨ab,u,fun z read => h z (hu z read)⟩

private theorem fill_vector {n : ℕ} (start : ℕ) (xs : Fin n → F) :
    Fill start (start+n) (fun z => (fun i : Fin n => z (start+i.val)) = xs) := by
  refine ⟨Nat.le_add_right _ _,fun i => Joint.Layout.lookup xs (i-start),fun z read => ?_⟩
  funext i
  simp only [read (start+i.val) (by omega) (by omega),Nat.add_sub_cancel_left]
  simp [Joint.Layout.lookup]

private theorem fill_words (start count width : ℕ) (xs : ℕ → ℕ)
    (fits : ∀ i < count, xs i < 2^width) :
    Fill start (start+count*width) (fun z => Bits z start (count*width) ∧
      ∀ i < count, value z (start+i*width) width = xs i) := by
  let matrix := fun i : Fin count => natBits width (xs i)
  refine ⟨Nat.le_add_right _ _,fun i => Joint.Layout.matrix matrix (i-start),fun z read => ?_⟩
  constructor
  · intro i hi
    simp only [read (start+i) (by omega) (by omega),Nat.add_sub_cancel_left,Joint.Layout.matrix]
    split
    · exact bitWord_isBit _
    · exact Or.inl rfl
  · intro i hi
    have eq : readBits z (start+i*width) width = matrix ⟨i,hi⟩ := by
      funext j
      have lt : i*width+j.val < count*width := by
        apply (Nat.add_lt_add_left j.isLt (i*width)).trans_le
        rw [← Nat.succ_mul]
        exact Nat.mul_le_mul_right width hi
      rw [readBits,read _ (by omega) (by omega)]
      exact Joint.Layout.matrix_at matrix ⟨i,hi⟩ j
    rw [value,eq]
    exact bitsNat_natBits (fits i hi)

private theorem fill_slot (l : Layout) (start : ℕ) (x : OpSlotBits l.geometry) :
    Fill start (start+l.slotWidth) (fun z => (Slot.columns l.geometry start).values z = x) := by
  let y := { x with pad := 1 - x.pad }
  refine ⟨Nat.le_add_right _ _,fun i => y.word (i-start),fun z read => ?_⟩
  let u := fun i => z (start+(i-112))
  have same := OpSlotBits.ofWords_word y u 0 (by
    intro k hk
    have eq : Words.opWords l.geometry = l.slotWidth := by
      simp [Words.opWords,Geometry.opWidth,Layout.slotWidth,Layout.geometry,
        Layout.addressWidth,Geometry.addrWidth,two_mul,Nat.add_assoc]
    rw [eq] at hk
    simp only [u,Words.op,zero_mul,Nat.add_zero,Nat.add_sub_cancel_left]
    simp only [read (start+k) (by omega) (by omega),Nat.add_sub_cancel_left])
  let invert := fun b : OpSlotBits l.geometry => { b with pad := 1 - b.pad }
  have left : (Slot.columns l.geometry start).values z =
      invert (OpSlotBits.ofWords l.geometry u 0) := by
    simp [Slot.columns,Slot.values,invert,OpSlotBits.ofWords,u,Words.op,Words.opPad,
      Words.opIsWrite,Words.opIsRam,Words.opAddr,Words.opVr,Words.opVw,Words.opRt,Words.opDiff,
      Geometry.opWidth,Nat.add_assoc,Function.comp_def]
  simp only [left,same]
  simp [invert,y]

private theorem fill_slots (l : Layout) (start k : ℕ) (xs : List (Joint.Access l.geometry))
    (ok : Joint.Checked l.geometry k xs) :
    Fill start (start+xs.length*l.slotWidth)
      (fun z => accesses z l start k xs.length = xs) := by
  induction xs generalizing start k with
  | nil => exact ⟨by simp,fun _ => 0,fun _ _ => rfl⟩
  | cons x xs ih =>
    obtain ⟨prev,_,checked⟩ := ok
    have both := (fill_slot l start x.1).join (ih (start+l.slotWidth) _ checked)
    rw [List.length_cons,Nat.succ_mul,show start+(xs.length*l.slotWidth+l.slotWidth) =
      start+l.slotWidth+xs.length*l.slotWidth by omega]
    apply both.implies
    intro z h
    rw [accesses,h.1,h.2,← prev]

private theorem fill_header (prior next : Joint.Endpoints.Root) :
    Fill 0 9 (fun z => z 0 = 1 ∧ (fun i : Fin 4 => z (1+i.val)) = prior ∧
      (fun i : Fin 4 => z (5+i.val)) = next) := by
  have one : Fill 0 1 (fun z => z 0 = 1) :=
    ⟨by decide,fun _ => 1,fun _ read => read 0 (by decide) (by decide)⟩
  exact one.join ((fill_vector 1 prior).join (fill_vector 5 next))

private theorem fill_tx (l : Layout) (tx : Joint.History.Id) :
    Fill (l.switchCol+(routingPlan l.slots l.rom l.ram).switches.size)
      (limit l) (fun z => l.mode = .history → transaction z l = tx) := by
  unfold limit
  by_cases h : l.mode = .history
  · rw [h]
    exact (fill_vector _ tx).implies fun _ eq _ => eq
  · exact ⟨Nat.le_add_right _ _,fun _ => 0,fun _ _ he => (h he).elim⟩

private def Bank (z : Memory.Env) (l : Layout) (start : ℕ) (m : Machine) : Prop :=
  Bits z start (l.ram*32) ∧
  ∀ i < l.ram, value z (start+i*32) 32 = (m.memory (l.geometry.romSize+i)).value

private def Stamps (z : Memory.Env) (l : Layout) (m : Machine) : Prop :=
  let start := finStart l+l.ram*32
  Bits z start (l.ram*l.stampWidth) ∧
  ∀ i < l.ram, value z (start+i*l.stampWidth) l.stampWidth =
    (m.memory (l.geometry.romSize+i)).stamp

private theorem fill_bank {l : Layout} (start : ℕ) (m : Machine)
    (width : l.ram = l.geometry.ramSize)
    (fits : ∀ i < l.geometry.cells, (m.memory i).value < 2^32) :
    Fill start (start+l.ram*32) (fun z => Bank z l start m) :=
  fill_words start l.ram 32 (fun i => (m.memory (l.geometry.romSize+i)).value)
    fun _ h => fits _ (Nat.add_lt_add_left (width ▸ h) _)

private theorem fill_stamps {l : Layout} (m : Machine) (width : l.ram = l.geometry.ramSize)
    (fits : m.memory.Fits l.geometry) :
    Fill (finStart l+l.ram*32) l.stateCol (fun z => Stamps z l m) := by
  have endEq : l.stateCol = finStart l+l.ram*32+l.ram*l.stampWidth := by
    unfold Layout.stateCol Layout.bitInputs finStart opStart
    rw [Nat.mul_add]
    omega
  rw [endEq]
  exact fill_words _ l.ram l.stampWidth (fun i => (m.memory (l.geometry.romSize+i)).stamp)
    fun _ h => (fits _ (Nat.add_lt_add_left (width ▸ h) _)).2

private theorem Bank.image_eq {z : Memory.Env} {l : Layout} {start : ℕ} {m : Machine}
    {rom : Joint.Rom l.geometry} (bank : Bank z l start m)
    (width : l.ram = l.geometry.ramSize) (same : Joint.Matches rom m) (fin : Bool) :
    image l.geometry (machine z l rom start fin) = image l.geometry m := by
  funext i
  simp only [image,machine]
  split
  · next hi => exact (same ⟨i,hi⟩).symm
  · next hi =>
    have lt : i.val < l.geometry.romSize + l.geometry.ramSize := i.isLt
    rw [bank.2 _ (by omega),Nat.add_sub_of_le (by omega : l.geometry.romSize ≤ i.val)]

private theorem Stamps.drop_eq {z : Memory.Env} {l : Layout} {m : Machine}
    (rom : Joint.Rom l.geometry) (bank : Bank z l (finStart l) m)
    (stamps : Stamps z l m) (width : l.ram = l.geometry.ramSize) :
    (memoryWords l (machine z l rom (finStart l) true)).drop l.geometry.romSize =
      (memoryWords l m).drop l.geometry.romSize := by
  apply List.ext_getElem (by simp [memoryWords,cells])
  intro i hi _
  have lt : i < l.ram := by simpa [memoryWords,cells,width,Geometry.cells] using hi
  simp only [memoryWords,cells,List.getElem_drop,List.getElem_map,List.getElem_range,machine,
    dite_eq_right (show ¬l.geometry.romSize+i < l.geometry.romSize by omega),
    Nat.add_sub_cancel_left,↓reduceIte,bank.2 _ lt,stamps.2 _ lt]

private def CompleteApp (l : Layout) (app : Fragment) (prog : Joint.Program) : Prop :=
  l.width = prog.width ∧ l.inputs = prog.inputWidth ∧
  ∀ s ports t, prog.step l.geometry s ports t →
    ∃ aux : Fin l.inputs → F, ∀ z : Memory.Env, z 0 = 1 →
      (fun i : Fin prog.width => z (l.stateCol+i.val)) = s →
      (fun i : Fin l.inputs => z (l.auxCol+i.val)) = aux →
      Joint.Checked l.geometry 0 (accesses z l (opStart l) 0 l.slots) →
      (Joint.slots (accesses z l (opStart l) 0 l.slots)).map OpSlot.port = ports →
      RowsHold z app.gates.toList ∧ Endpoint.words z app.output = List.ofFn t

private structure Packed {σ : Type} (z : Memory.Env) (l : Layout) (w : Step σ) : Prop where
  first : Bank z l 9 w.before
  checked : Joint.Checked l.geometry 0 (accesses z l (opStart l) 0 l.slots)
  slots : Joint.slots (accesses z l (opStart l) 0 l.slots) = w.slots
  last : Bank z l (finStart l) w.after
  stamps : Stamps z l w.after

section

variable {l : Layout} {prog : Joint.Program} {w : Step (Fin prog.width → F)}
  {rom : Joint.Rom l.geometry} {data : Vector ℕ l.rom} {app : Fragment}

private theorem fill_memory (width : l.ram = l.geometry.ramSize)
    (bounds : GeometryBounds l.geometry) (h : Holds K l.geometry (prog.step l.geometry) w) :
    Fill 9 l.stateCol (fun z => Packed z l w) := by
  obtain ⟨len,_,first,last,rows,_⟩ := (holds_iff_rows bounds).mp h
  obtain ⟨xs,slots,checked⟩ := Joint.encode_slots rows
  have count : xs.length = l.slots := by
    rw [← slots,Joint.slots,List.length_map] at len
    exact len
  have ops := fill_slots l (opStart l) 0 xs checked
  rw [count] at ops
  have firstMem := fill_bank 9 w.before width first
  have lastMem := fill_bank (finStart l) w.after width (fun i hi => (last i hi).1)
  apply (firstMem.join (ops.join (lastMem.join (fill_stamps _ width last)))).implies
  rintro z ⟨init,eq,fin,stamps⟩
  exact ⟨init,eq.symm ▸ checked,eq.symm ▸ slots,fin,stamps⟩

private theorem fill_app (appOk : CompleteApp l app prog)
    (step : prog.step l.geometry w.input w.ports w.output) :
    Fill l.stateCol l.switchCol (fun z => z 0 = 1 → Packed z l w →
      RowsHold z app.gates.toList ∧
      Endpoint.words z (Endpoint.columns l.stateCol l.width) = List.ofFn w.input ∧
      Endpoint.words z app.output = List.ofFn w.output) := by
  obtain ⟨aux,realize⟩ := appOk.2.2 _ _ _ step
  have state := fill_vector l.stateCol w.input
  have eq : l.stateCol+prog.width = l.auxCol := by rw [Layout.auxCol,appOk.1]
  rw [eq] at state
  apply (state.join (fill_vector l.auxCol aux)).implies
  rintro z ⟨input,inputs⟩ one mem
  obtain ⟨gates,output⟩ := realize z one input inputs mem.checked (by rw [mem.slots];rfl)
  refine ⟨gates,?_,output⟩
  rw [Endpoint.words_columns,appOk.1,input]

private def requests {σ : Type} (l : Layout) (w : Step σ) :=
  wireWords K l.geometry (MemOp.read l.geometry) 0 w.slots ++
    (memoryWords l w.after).drop l.geometry.romSize

private theorem find_wire (route : Routable l) (size : l.rom = l.geometry.romSize)
    (width : l.ram = l.geometry.ramSize) (h : Holds K l.geometry (prog.step l.geometry) w) :
    ∃ wire, Wired (routingPlan l.slots l.rom l.ram)
      ((source K l.geometry w.before w.slots).map ofZ) ((requests l w).map ofZ) wire := by
  have len : w.slots.length = l.slots := h.width
  apply route
  · simp [source,cells,wireWords_length,len,Geometry.cells,size,width]
  · simp [requests,memoryWords,cells,wireWords_length,len,Geometry.cells,width]
  · have sub : (requests l w).Sublist (target K l.geometry w.after w.slots) :=
      (List.drop_sublist _ _).append_left _
    have le := Multiset.coe_le.mpr
      (sub.subperm.trans (route_iff.mp (network_sound h.wiring)).symm.subperm)
    exact Multiset.map_le_map (f := ofZ) le

private theorem mapped {xs : List F} {ys : List K} (h : xs.map toZ = ys) :
    xs = ys.map ofZ := by
  rw [← h]
  simp [List.map_map,Function.comp_def,ofZ_toZ]

private def supply (z : Memory.Env) (l : Layout) (data : Vector ℕ l.rom) :=
  evalAll z (srcForms l (concrete l data).sources (ramForms 9 l.ram).toArray (opStart l))

private def demand (z : Memory.Env) (l : Layout) :=
  evalAll z (dstForms l (ramForms (finStart l) l.ram).toArray (opStart l))

private theorem Packed.records_eq {z : Memory.Env} (pack : Packed z l w)
    (contents : data.toArray.toList = List.ofFn fun i => (rom i).val)
    (width : l.ram = l.geometry.ramSize) (bounds : GeometryBounds l.geometry)
    (same : Joint.Matches rom w.before) :
    supply z l data = (source K l.geometry w.before w.slots).map ofZ ∧
    demand z l = (requests l w).map ofZ := by
  have first := init_words contents width pack.first.1
  have initial : cells l.geometry (reset (machine z l rom 9 false)).memory =
      cells l.geometry (reset w.before).memory := by
    apply Joint.cells_congr
    intro i hi
    exact congrArg (fun v => ProtogaLattice.Protocols.Memory.Cell.mk v 0)
      (congrFun (pack.first.image_eq width same false) ⟨i,hi⟩)
  rw [memoryWords,initial] at first
  have last := final_words (z := z) (start := finStart l) rom (rom_size data rom contents)
    width pack.last.1 pack.stamps.1
  rw [pack.stamps.drop_eq rom pack.last width] at last
  have small : 0+l.slots < 2^l.geometry.wTs := by rw [Nat.zero_add];exact bounds.room
  have writes := slot_records (z := z) (l := l) (opStart l) 0 l.slots true bounds small pack.checked
  have reads := slot_records (z := z) (l := l) (opStart l) 0 l.slots false bounds small pack.checked
  simp only [↓reduceIte,Bool.false_eq_true,pack.slots,evalAll] at reads writes
  simp only [evalAll] at first last
  constructor
  · apply mapped
    simp only [supply,srcForms,source,evalAll,List.map_append,first,writes]
  · apply mapped
    simp only [demand,dstForms,requests,evalAll,List.map_append,reads]
    exact congrArg (fun xs => wireWords K l.geometry (MemOp.read l.geometry) 0 w.slots ++ xs) last

private theorem fill_switches (contents : data.toArray.toList = List.ofFn fun i => (rom i).val)
    (width : l.ram = l.geometry.ramSize) (bounds : GeometryBounds l.geometry)
    (route : Routable l) (h : Holds K l.geometry (prog.step l.geometry) w)
    (same : Joint.Matches rom w.before) :
    let net := routingPlan l.slots l.rom l.ram
    Fill l.switchCol (l.switchCol+net.switches.size) (fun z => Packed z l w →
      ∃ wire, Wired net (supply z l data) (demand z l) wire ∧
        ∀ i < net.switches.size, z (l.switchCol+i) = wire ((supply z l data).length+2*i)) := by
  obtain ⟨wire,wired⟩ := find_wire route (rom_size data rom contents) width h
  let net := routingPlan l.slots l.rom l.ram
  let src := (source K l.geometry w.before w.slots).map ofZ
  let values := fun i : Fin net.switches.size => wire (src.length+2*i.val)
  apply (fill_vector l.switchCol values).implies
  intro z columns mem
  obtain ⟨left,right⟩ := mem.records_eq contents width bounds same
  rw [left,right]
  exact ⟨wire,wired,fun i hi => congrFun columns ⟨i,hi⟩⟩

variable {prior next : Joint.Endpoints.Root} {tx : Joint.History.Id}

private theorem publish_step {z : Memory.Env}
    (input : (fun i : Fin 4 => z (1+i.val)) = prior)
    (output : (fun i : Fin 4 => z (5+i.val)) = next)
    (idEq : l.mode = .history → transaction z l = tx)
    (step : StateStep l.mode prog rom prior next tx w.input w.output w.before w.after) :
    StateRelation z l (routingPlan l.slots l.rom l.ram).switches.size
      (List.ofFn (Endpoint.root prog rom l.mode w.input w.before))
      (List.ofFn (Endpoint.root prog rom l.mode w.output w.after)) := by
  simp only [StateRelation,rootWords,Endpoint.words_columns,input,output,beq_iff_eq]
  simp only [StateStep] at step
  split
  · rename_i hist
    rw [ite_eq_left hist] at step
    rw [step,Joint.History.advance,Endpoint.digest_words,← idEq hist,hist]
    rfl
  · rename_i non
    rw [ite_eq_right non] at step
    exact ⟨congrArg List.ofFn step.1,congrArg List.ofFn step.2⟩

private theorem Packed.roots {z : Memory.Env} (mem : Packed z l w)
    (contents : data.toArray.toList = List.ofFn fun i => (rom i).val)
    (width : l.ram = l.geometry.ramSize) (appOk : CompleteApp l app prog)
    (initial : Joint.Matches rom w.before) (final : Joint.Matches rom w.after)
    (input : (fun i : Fin 4 => z (1+i.val)) = prior)
    (output : (fun i : Fin 4 => z (5+i.val)) = next)
    (idEq : l.mode = .history → transaction z l = tx)
    (inState : Endpoint.words z (Endpoint.columns l.stateCol l.width) = List.ofFn w.input)
    (outState : Endpoint.words z app.output = List.ofFn w.output)
    (step : StateStep l.mode prog rom prior next tx w.input w.output w.before w.after) :
    StateRelation z l (routingPlan l.slots l.rom l.ram).switches.size
      (boundaryHash l.mode (Endpoint.words z (concrete l data).header)
        (Endpoint.words z (ramForms 9 l.ram).toArray)
        (Endpoint.words z (Endpoint.columns l.stateCol l.width)))
      (boundaryHash l.mode (Endpoint.words z (concrete l data).header)
        (Endpoint.words z (ramForms (finStart l) l.ram).toArray)
        (Endpoint.words z app.output)) := by
  rw [inState,outState,
    endpoint_eq w.input 9 false contents width appOk.1 appOk.2.1 mem.first.1,
    endpoint_eq w.output (finStart l) true contents width appOk.1 appOk.2.1 mem.last.1]
  have h := publish_step (w := w) input output idEq step
  simp only [Endpoint.root,mem.first.image_eq width initial false,
    mem.last.image_eq width final true] at h ⊢
  exact h

private theorem fill_step (contents : data.toArray.toList = List.ofFn fun i => (rom i).val)
    (width : l.ram = l.geometry.ramSize) (bounds : GeometryBounds l.geometry)
    (route : Routable l) (appOk : CompleteApp l app prog)
    (h : Holds K l.geometry (prog.step l.geometry) w)
    (initial : Joint.Matches rom w.before) (final : Joint.Matches rom w.after)
    (step : StateStep l.mode prog rom prior next tx w.input w.output w.before w.after) :
    Fill 0 (limit l) (fun z => z 0 = 1 ∧ Ready z l app data ∧
      (fun i : Fin 4 => z (1+i.val)) = prior ∧ (fun i : Fin 4 => z (5+i.val)) = next ∧
      (l.mode = .history → transaction z l = tx) ∧
      (decode z l app rom prog).ports = w.ports) := by
  have mem := fill_memory width bounds h
  have application := fill_app (w := w) appOk h.application
  have switches := fill_switches contents width bounds route h initial
  apply ((fill_header prior next).join
    (mem.join (application.join (switches.join (fill_tx l tx))))).implies
  rintro z ⟨⟨one,input,output⟩,packed,realize,wired,idEq⟩
  obtain ⟨gates,inState,outState⟩ := realize one packed
  have roots := packed.roots contents width appOk initial final input output idEq
    inState outState step
  refine ⟨one,⟨gates,packed.first.1,packed.checked,packed.last.1,packed.stamps.1,?_,roots⟩,
    input,output,idEq,?_⟩
  · simpa only [supply,evalAll,List.length_map,opStart,finStart,demand] using wired packed
  · simp only [decode,Step.ports,packed.slots]

private theorem seed_exists {ports : List (Option PortAccess)}
    (contents : data.toArray.toList = List.ofFn fun i => (rom i).val)
    (width : l.ram = l.geometry.ramSize) (bounds : GeometryBounds l.geometry)
    (route : Routable l) (appOk : CompleteApp l app prog)
    (run : Executes l.mode prog rom prior next tx ports) :
    ∃ seed : Memory.Env, seed 0 = 1 ∧ ∀ z : Memory.Env, (∀ i < limit l, z i = seed i) →
      Ready z l app data ∧ (fun i : Fin 4 => z (1+i.val)) = prior ∧
      (fun i : Fin 4 => z (5+i.val)) = next ∧ (l.mode = .history → transaction z l = tx) ∧
      (decode z l app rom prog).ports = ports := by
  obtain ⟨m,n,s,t,same,initial,step,exec,roots⟩ := run
  obtain ⟨final,agree,hold⟩ := step_complete K bounds.room initial step.1 step exec
  have last : Joint.Matches rom final := by
    intro i
    have hi : i.val < l.geometry.cells := i.isLt.trans_le (Nat.le_add_right _ _)
    exact (congrFun agree ⟨i,hi⟩).trans ((rom_unchanged exec i.isLt).trans (same i))
  obtain ⟨_,seed,filled⟩ := fill_step contents width bounds route appOk hold same last
    (same_state agree roots)
  refine ⟨seed,(filled seed (fun _ _ _ => rfl)).1,fun z assigned => ?_⟩
  simpa only [Step.ports,honestSlots_ports] using (filled z (fun i _ => assigned i)).2

end

#audit_axioms CreateHistory.JointCircuit.Lowering.seed_exists private_in scripts.Create.JointSeed

end CreateHistory.JointCircuit.Lowering
