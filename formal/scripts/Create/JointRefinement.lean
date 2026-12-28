import scripts.Create.JointLoweringProof

namespace CreateHistory.JointCircuit.Lowering

open ProtogaLattice.Exec Circuit Memory
open private pack from scripts.Create.Joint
open private evalAll boundaryHash Bits ramForms words_len accesses
  records ramSource ramTarget stampForms srcForms dstForms ram_length stamp_length
  from scripts.Create.JointLoweringProof

variable {z : Memory.Env}

open ProtogaLattice.Protocols.Memory hiding pack
open ProtogaLattice.Protocols.Memory.Unified
open Fin.CommRing

local notation "K" => ZMod fieldModulus

private def readBits (z : Memory.Env) (start n : ℕ) : Fin n → F :=
  fun j => z (start+j.val)

private def value (z : Memory.Env) (start n : ℕ) : ℕ :=
  bitsNat (readBits z start n)

private theorem bit_sum (z : Memory.Env) (start n : ℕ) :
    (pack start n).eval z = bitsWord (readBits z start n) := by
  induction n generalizing start with
  | zero => simp [pack,Lin.eval,bitsWord,chunkWord]
  | succ n ih =>
    have tail : (fun j : Fin n => readBits z start (n+1) j.succ) = readBits z (start+1) n := by
      funext j
      simp [readBits,Nat.add_assoc,Nat.add_comm 1]
    rw [bitsWord,List.ofFn_succ,tail,chunkWord,← bitsWord,← ih]
    change _ = z (start+0) + 2 * _
    simp only [pack,Lin.eval,List.map_map,zero_add,Nat.add_zero,
      List.range_succ_eq_map,List.map_cons,List.sum_cons,pow_zero,natWord_one,one_mul]
    rw [← List.sum_map_mul_left]
    congr 2
    apply List.map_congr_left
    intro i _
    simp only [Function.comp_apply,pow_succ,natWord_mul,show natWord 2 = 2 by rfl,
      show start+i.succ = start+1+i by omega]
    ring

private theorem pack_value {n start : ℕ} (h : Bits z start n) :
    (pack start n).eval z = natWord (value z start n) := by
  rw [bit_sum]
  exact bitsWord_eq fun i => h _ i.isLt

private theorem block_bits {width start n : ℕ} (h : Bits z start (n*width))
    {i : ℕ} (lt : i < n) : Bits z (start+i*width) width := by
  intro j hj
  rw [Nat.add_assoc]
  exact h _ ((Nat.add_lt_add_left hj (i*width)).trans_le (by
    rw [← Nat.succ_mul]; exact Nat.mul_le_mul_right width lt))

private theorem ram_get {start i n : ℕ} (lt : i < n) :
    (ramForms start n)[i]'(by rw [ram_length]; exact lt) = pack (start+i*32) 32 := by
  induction n generalizing start i with
  | zero => omega
  | succ n ih =>
    cases i with
    | zero => simp [ramForms]
    | succ i =>
      simp only [ramForms,List.getElem_cons_succ]
      rw [ih (by omega),show start+32+i*32 = start+i.succ*32 by omega]

private theorem stamp_get {l : Layout} {start i j : ℕ} {xs : List Linear} (lt : j < xs.length) :
    (stampForms l start i xs)[j]'(by rw [stamp_length];exact lt) =
      ramTarget l (i+j) xs[j] (pack (start+j*l.stampWidth) l.stampWidth) := by
  induction xs generalizing start i j with
  | nil => simp at lt
  | cons x xs ih =>
    cases j with
    | zero => simp [stampForms]
    | succ j =>
      simp only [List.length_cons,Nat.succ_lt_succ_iff] at lt
      simp only [stampForms,List.getElem_cons_succ]
      rw [ih lt,show i+1+j=i+j.succ by omega,Nat.succ_mul,
        show start+l.stampWidth+j*l.stampWidth=start+(j*l.stampWidth+l.stampWidth) by omega]

private theorem access_length (z : Memory.Env) (l : Layout) (start k n : ℕ) :
    (accesses z l start k n).length = n := by
  induction n generalizing start k <;> simp_all [accesses]

private theorem slot_records {l : Layout} (start k n : ℕ) (write : Bool)
    (bounds : GeometryBounds l.geometry) (small : k+n < 2^l.geometry.wTs)
    (checked : Joint.Checked l.geometry k (accesses z l start k n)) :
    (evalAll z (records l (if write then JointProgram.source else JointProgram.target) start n)).map
      toZ = wireWords K l.geometry (if write then MemOp.write l.geometry else MemOp.read l.geometry)
        k (Joint.slots (accesses z l start k n)) := by
  induction n generalizing k start with
  | zero => rfl
  | succ n ih =>
    let s := Slot.columns l.geometry start
    rw [accesses,Joint.Checked] at checked
    obtain ⟨_,ok,rest⟩ := checked
    have port := Slot.packed_value s z (Lin.ofConst (natWord k)) write bounds
      (by omega : k < _) (Lin.eval_ofConst ..)
      ((Slot.rows_iff s z _ k (Lin.eval_ofConst ..)).mpr ok)
    have rem := ih (start+l.slotWidth) (Joint.advance k (s.values z).decode)
      (by unfold Joint.advance;split <;> omega) rest
    rw [records,evalAll,List.map_cons,List.map_cons,port,rem]
    rw [accesses]
    simp only [Joint.slots,List.map_cons,wireWords,Joint.portWord,Joint.advance]
    cases h : (s.values z).decode.pad <;> simp [OpSlot.port,h,s] at *

private def machine (z : Memory.Env) (l : Layout) (rom : Joint.Rom l.geometry)
    (start : ℕ) (final : Bool) : Machine :=
  ⟨fun i => if h : i < l.geometry.romSize then ⟨(rom ⟨i,h⟩).val,0⟩ else
    let j := i-l.geometry.romSize
    let stamp := if final then value z (start+l.ram*32+j*l.stampWidth) l.stampWidth else 0
    ⟨value z (start+j*32) 32,stamp⟩,0⟩

private theorem matches_machine {l : Layout} (z : Memory.Env) (rom : Joint.Rom l.geometry)
    (start : ℕ) (fin : Bool) : Joint.Matches rom (machine z l rom start fin) := by
  intro i
  simp [machine]

private theorem machine_fits {l : Layout} (z : Memory.Env) (rom : Joint.Rom l.geometry)
    (start : ℕ) (fin : Bool) : (machine z l rom start fin).memory.Fits l.geometry := by
  intro i _
  simp only [machine]
  split
  · exact ⟨(rom _).isLt,by simp⟩
  · cases fin with
    | false => exact ⟨bitsNat_lt _,by simp⟩
    | true => exact ⟨bitsNat_lt _,bitsNat_lt _⟩

private theorem rom_size {l : Layout} (data : Vector ℕ l.rom) (rom : Joint.Rom l.geometry)
    (contents : data.toArray.toList = List.ofFn fun i => (rom i).val) :
    l.rom = l.geometry.romSize := by simpa using congrArg List.length contents

private def memoryWords (l : Layout) (m : Machine) :=
  (cells l.geometry m.memory).map (fun t => (t.word l.geometry : K))

private theorem init_words {l : Layout} {data : Vector ℕ l.rom} {rom : Joint.Rom l.geometry}
    (contents : data.toArray.toList = List.ofFn fun i => (rom i).val)
    (width : l.ram = l.geometry.ramSize) (bits : Bits z 9 (l.ram*32)) :
    (evalAll z ((concrete l data).sources ++ (ramForms 9 l.ram).toArray.mapIdx (ramSource l)).toList).map toZ =
      memoryWords l (reset (machine z l rom 9 false)) := by
  have size := rom_size data rom contents
  apply List.ext_getElem
  · simp [evalAll,memoryWords,concrete,cells,Geometry.cells,ram_length,size,width]
  intro i hi hk
  simp only [evalAll,Array.toList_append,concrete,Array.toList_ofFn,Array.toList_mapIdx,
    List.getElem_map,memoryWords,cells,List.getElem_range,reset,Tuple.word,
    machine]
  by_cases lt : i < l.rom
  · have entry : data[(⟨i,lt⟩ : Fin l.rom)] = (rom ⟨i,by omega⟩).val := by
      have e := congrArg (fun xs => xs[i]?) contents
      simpa [List.getElem?_eq_getElem (show i < data.toArray.toList.length by simpa using lt),
        List.getElem?_eq_getElem (show i < (List.ofFn fun i => (rom i).val).length by
          rw [List.length_ofFn];omega)] using e
    rw [List.getElem_append_left (by simpa using lt),List.getElem_ofFn,Lin.eval_add,
      Lin.eval_ofConst,Lin.eval_ofConst]
    simp only [dite_eq_left (show i < l.geometry.romSize by omega),entry,mul_zero,add_zero,
      Layout.stride]
    rw [mul_comm (natWord i),← natWord_mul,← natWord_add]
    exact toZ_ofNat _
  · have hi' : i-l.rom < l.ram := by
      simp only [memoryWords,cells,List.length_map,List.length_range,Geometry.cells] at hk
      omega
    rw [List.getElem_append_right (by simp;omega)]
    simp only [List.length_ofFn,List.getElem_mapIdx]
    rw [ram_get hi',ramSource,Lin.eval_add,pack_value (block_bits bits hi'),Lin.eval_ofConst]
    simp only [← size,dite_eq_right lt,Layout.stride,
      Nat.add_sub_of_le (show l.rom ≤ i by omega),mul_zero,add_zero]
    rw [mul_comm (natWord i),← natWord_mul,← natWord_add]
    exact toZ_ofNat _

private theorem final_words {l : Layout} (rom : Joint.Rom l.geometry) {start : ℕ}
    (size : l.rom = l.geometry.romSize) (width : l.ram = l.geometry.ramSize)
    (bits : Bits z start (l.ram*32))
    (stamps : Bits z (start+l.ram*32) (l.ram*l.stampWidth)) :
    (evalAll z (stampForms l (start+l.ram*32) 0 (ramForms start l.ram))).map toZ =
      (memoryWords l (machine z l rom start true)).drop l.geometry.romSize := by
  apply List.ext_getElem
  · simp [evalAll,memoryWords,cells,Geometry.cells,stamp_length,ram_length,width]
  intro i hi _
  have lt : i < l.ram := by simpa [evalAll,stamp_length,ram_length] using hi
  simp only [evalAll,List.getElem_map,memoryWords,List.getElem_drop,cells,List.getElem_range,
    Tuple.word,machine,dite_eq_right (show ¬l.geometry.romSize+i < l.geometry.romSize by omega),
    Nat.add_sub_cancel_left,↓reduceIte]
  rw [stamp_get (by rw [ram_length];exact lt),ram_get lt,ramTarget,ramSource,
    Lin.eval_add,Lin.eval_add,Lin.eval_smul,Lin.eval_ofConst,
    pack_value (block_bits bits lt),pack_value (block_bits stamps lt),Nat.zero_add]
  simp only [Layout.stride,size]
  rw [mul_comm (natWord (l.geometry.romSize+i)),← natWord_mul,← natWord_mul,
    ← natWord_add,← natWord_add]
  exact toZ_ofNat _

private def opStart (l : Layout) := 9+l.ram*32
private def finStart (l : Layout) := opStart l+l.slots*l.slotWidth

def decode (z : Memory.Env) (l : Layout) (app : Fragment) (rom : Joint.Rom l.geometry)
    (prog : Joint.Program) : Step (Fin prog.width → F) :=
  ⟨machine z l rom 9 false, machine z l rom (finStart l) true,
   fun i => z (l.stateCol+i.val), fun i => (Endpoint.words z app.output).getD i.val 0,
   Joint.slots (accesses z l (opStart l) 0 l.slots)⟩

private theorem decode_width (z : Memory.Env) (l : Layout) (app : Fragment)
    (rom : Joint.Rom l.geometry) (prog : Joint.Program) :
    (decode z l app rom prog).slots.length = l.geometry.bOps := by
  simp only [decode,Joint.slots,List.length_map,access_length]
  rfl

private theorem wiring_of_rows {l : Layout} {data : Vector ℕ l.rom} {rom : Joint.Rom l.geometry}
    {app : Fragment} (prog : Joint.Program)
    (contents : data.toArray.toList = List.ofFn fun i => (rom i).val)
    (width : l.ram = l.geometry.ramSize) (bounds : GeometryBounds l.geometry)
    (first : Bits z 9 (l.ram*32))
    (checked : Joint.Checked l.geometry 0 (accesses z l (opStart l) 0 l.slots))
    (last : Bits z (finStart l) (l.ram*32))
    (stamps : Bits z (finStart l+l.ram*32) (l.ram*l.stampWidth))
    (route : (evalAll z (dstForms l (ramForms (finStart l) l.ram).toArray (opStart l)) : Multiset F) ≤
      evalAll z (srcForms l (concrete l data).sources (ramForms 9 l.ram).toArray (opStart l))) :
    Covers K l.geometry (decode z l app rom prog) := by
  have cover := Multiset.map_le_map (f := toZ) route
  have size := rom_size data rom contents
  have small : 0+l.slots < 2^l.geometry.wTs := by rw [Nat.zero_add];exact bounds.room
  have writes := slot_records (z := z) (l := l) (opStart l) 0 l.slots true bounds small checked
  have reads := slot_records (z := z) (l := l) (opStart l) 0 l.slots false bounds small checked
  change (evalAll z (records l JointProgram.source (opStart l) l.slots)).map toZ =
    wireWords K l.geometry (MemOp.write l.geometry) 0 (decode z l app rom prog).slots at writes
  change (evalAll z (records l JointProgram.target (opStart l) l.slots)).map toZ =
    wireWords K l.geometry (MemOp.read l.geometry) 0 (decode z l app rom prog).slots at reads
  have firstEq := init_words contents width first
  have lastEq := final_words (z := z) (start := finStart l) rom size width last stamps
  simp only [Multiset.map_coe,srcForms,dstForms,evalAll,List.map_append,finStart,opStart] at cover
  simp only [evalAll,opStart,finStart] at firstEq lastEq reads writes
  rw [reads,writes,firstEq,lastEq] at cover
  have len := (wireWords_length («K» := K) l.geometry (MemOp.read l.geometry) 0
    (decode z l app rom prog).slots).trans (decode_width ..)
  rw [Covers,target,← len,List.take_left,← List.drop_drop,List.drop_left,source]
  exact cover

private theorem ram_words {l : Layout} (rom : Joint.Rom l.geometry) (start : ℕ) (fin : Bool)
    (width : l.ram = l.geometry.ramSize) (bits : Bits z start (l.ram*32)) :
    Endpoint.words z (ramForms start l.ram).toArray =
      Joint.Committed.ramWords l.geometry (image l.geometry (machine z l rom start fin)) := by
  apply List.ext_getElem
  · rw [Joint.Committed.ramWords_length,words_len,List.size_toArray,ram_length,width]
  intro i hi _
  have lt : i < l.ram := by simpa [Endpoint.words,ram_length] using hi
  simp only [Endpoint.words,List.getElem_map,Joint.Committed.ramWords,
    List.getElem_drop,List.getElem_ofFn,image,machine,
    dite_eq_right (show ¬l.geometry.romSize+i < l.geometry.romSize by omega),Nat.add_sub_cancel_left]
  rw [ram_get lt,pack_value (block_bits bits lt)]

private theorem header_eq {l : Layout} {data : Vector ℕ l.rom} {rom : Joint.Rom l.geometry}
    {prog : Joint.Program} (contents : data.toArray.toList = List.ofFn fun i => (rom i).val)
    (width : l.ram = l.geometry.ramSize) (state : l.width = prog.width)
    (inputs : l.inputs = prog.inputWidth) :
    Endpoint.words z (concrete l data).header = Joint.Committed.header prog rom := by
  have size := rom_size data rom contents
  simp [Endpoint.words,concrete,Joint.Committed.header,Joint.programDigest,contents,
    Lin.eval_ofConst,Function.comp_def,size,width,state,inputs,JointProgram.Domain.tag]
  rfl

private theorem endpoint_eq {l : Layout} {data : Vector ℕ l.rom} {rom : Joint.Rom l.geometry}
    {prog : Joint.Program} (s : Fin prog.width → F) (start : ℕ) (fin : Bool)
    (contents : data.toArray.toList = List.ofFn fun i => (rom i).val)
    (width : l.ram = l.geometry.ramSize) (state : l.width = prog.width)
    (inputs : l.inputs = prog.inputWidth) (bits : Bits z start (l.ram*32)) :
    boundaryHash (Endpoint.words z (concrete l data).header)
      (Endpoint.words z (ramForms start l.ram).toArray) (List.ofFn s) =
      List.ofFn (Joint.Committed.commit prog rom (s,image l.geometry (machine z l rom start fin))) := by
  rw [header_eq contents width state inputs,ram_words rom start fin width bits]
  rw [Joint.Committed.commit,Joint.Committed.opening,Endpoint.digest_words,
    Joint.Committed.commitment,Endpoint.digest_words]
  rfl

private def StateStep {p : Geometry} (prog : Joint.Program)
    (rom : Joint.Rom p) (prior next : Joint.Endpoints.Root)
    (s t : Fin prog.width → F) (m n : Machine) : Prop :=
  prior = Joint.Committed.commit prog rom (s,image p m) ∧
  next = Joint.Committed.commit prog rom (t,image p n)

private def CommittedExecution {p : Geometry} (prog : Joint.Program) (rom : Joint.Rom p)
    (prior next : Joint.Endpoints.Root) (ports : List (Option PortAccess)) :
    Prop :=
  ∃ (m n : Machine) (s t : Fin prog.width → F), Joint.Matches rom m ∧
    (∀ i < p.cells, (m.memory i).value < 2^32) ∧
    prog.step p s ports t ∧ accessAll p m (ports.filterMap id) = some n ∧
    StateStep prog rom prior next s t m n

section
variable {p : Geometry} {prog : Joint.Program} {rom : Joint.Rom p}
  {prior next : Joint.Endpoints.Root}

private theorem same_state {s t : Fin prog.width → F} {m a b : Machine}
    (eq : image p a = image p b) (h : StateStep prog rom prior next s t m b) :
    StateStep prog rom prior next s t m a := by
  simpa only [StateStep,eq] using h

private theorem initial_small {w : Step (Fin prog.width → F)}
    (ok : Covered K p (prog.step p) w) : ∀ i < p.cells, (w.before.memory i).value < 2^32 := by
  intro i hi
  have mem : (0,i,(w.before.memory i).value) ∈ (inputs p w.before w.slots : Multiset Tuple) +
      (targets p w.after w.slots : Multiset Tuple) := by
    apply Multiset.mem_add.mpr
    left
    apply Multiset.mem_coe.mpr
    apply List.mem_append_left
    exact List.mem_map.mpr ⟨i,List.mem_range.mpr hi,rfl⟩
  exact (ok.ranges _ mem).2.2

private theorem execute_step {w : Step (Fin prog.width → F)}
    (fits : p.FitsWord fieldModulus) (ok : Covered K p (prog.step p) w)
    (same : Joint.Matches rom w.before)
    (roots : StateStep prog rom prior next w.input w.output w.before w.after) :
    CommittedExecution prog rom prior next w.ports := by
  obtain ⟨n,run,agree⟩ := covered_step_sound fits ok (real := w.before) rfl
  exact ⟨w.before,n,w.input,w.output,same,initial_small ok,ok.application,run,same_state agree roots⟩

end

private theorem geometry_bounds (l : Layout) (fits : l.geometry.FitsWord fieldModulus) :
    GeometryBounds l.geometry := by
  have field : fieldModulus < 2^64 := by decide
  have cap : l.geometry.cells * 2^(32+l.geometry.wTs) < 2^64 := fits.trans_lt field
  have pos : 1 ≤ l.geometry.wTs := Nat.succ_pos _
  have base : 33 ≤ 32+l.geometry.wTs := by omega
  have count : l.geometry.cells < 2^31 := by
    by_contra! high
    have le := Nat.mul_le_mul high (Nat.pow_le_pow_right (by decide : 0 < 2) base)
    exact (Nat.not_lt_of_ge le) cap
  have nonempty : 0 < l.geometry.cells := by
    unfold Geometry.cells Geometry.romSize Geometry.ramSize
    positivity
  have stamp : l.geometry.wTs ≤ 31 := by
    by_contra! large
    have le := Nat.mul_le_mul nonempty
      (Nat.pow_le_pow_right (by decide : 0 < 2) (by omega : 64 ≤ 32+l.geometry.wTs))
    exact (Nat.not_lt_of_ge le) cap
  have addr : l.geometry.addrWidth ≤ 30 := by
    by_contra! large
    have addr_le : 2^l.geometry.addrWidth ≤ l.geometry.cells := by
      unfold Geometry.addrWidth Geometry.cells Geometry.romSize Geometry.ramSize
      cases max_choice l.geometry.r l.geometry.μ with
      | inl left => rw [left];exact Nat.le_add_right _ _
      | inr right => rw [right];exact Nat.le_add_left _ _
    exact (Nat.not_lt_of_ge (Nat.pow_le_pow_right (by decide : 0 < 2) large)) (addr_le.trans_lt count)
  exact ⟨Nat.pow_le_pow_right (by decide) stamp,Nat.pow_le_pow_right (by decide) addr,Nat.lt_log2_self⟩

def Implements (l : Layout) (app : Fragment) (prog : Joint.Program) : Prop :=
  l.width = prog.width ∧ l.inputs = prog.inputWidth ∧
  ∀ (z : Memory.Env) (rom : Joint.Rom l.geometry), z 0 = 1 →
    Joint.Checked l.geometry 0 (accesses z l (opStart l) 0 l.slots) → RowsHold z app.gates.toList →
    let w := decode z l app rom prog
    prog.step l.geometry w.input w.ports w.output

end CreateHistory.JointCircuit.Lowering
