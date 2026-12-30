import BindingModel

open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Protocols.Memory
open ProtogaLattice.Protocols.Memory.MemoryTrace
open Circuit

namespace JointBridge.Ports

open private Pin Line Equation Values gate writes fired switches encodes flags from BindingModel

private def activationRows (pin : Nat → Pin) (rs : List Nat) : List Equation :=
  ((rs.map fun i => gate (pin i)).eraseDups.mergeSort).map fun c =>
    Row.product (.var c) (.var c - .ofConst 1) 0

private theorem activationRows_iff {pin : Nat → Pin} {rs : List Nat} {z : Values} :
    RowsHold z (activationRows pin rs) ↔ switches z pin rs := by
  simp only [RowsHold, activationRows, List.forall_mem_map, List.mem_mergeSort,
    List.mem_eraseDups, Row.product_holds, Lin.eval_var, Lin.eval_sub, Lin.eval_ofConst,
    Lin.eval_zero, Memory.mul_sub_one_eq_zero_iff, Memory.IsBit, switches]

private def activeLine (pin : Nat → Pin) (rs : List Nat) : Line :=
  ⟨0, rs.map fun i => (gate (pin i), 1)⟩

private theorem activeLine_eval {z : Values} {pin : Nat → Pin} {rs : List Nat}
    (bits : switches z pin rs) :
    (activeLine pin rs).eval z = Memory.natWord (rs.filter fun i => fired z (pin i)).length := by
  simp only [activeLine, Lin.eval, List.map_map, Function.comp_def, one_mul, zero_add]
  induction rs with
  | nil => rfl
  | cons i rs ih =>
    rw [List.map_cons, List.sum_cons, ih (fun j hj => bits j (List.mem_cons_of_mem i hj))]
    rcases bits i List.mem_cons_self with h | h
    · simp [fired, h]
    · simp [fired, h, Memory.natWord_add, Memory.natWord_one, add_comm]

private theorem activeLine_eq_bit {z : Values} {pin : Nat → Pin} {rs : List Nat}
    (bits : switches z pin rs) (bound : rs.length < Params.v1Modulus) (b : Bool) :
    (activeLine pin rs).eval z = Memory.bitWord b ↔
      (rs.filter fun i => fired z (pin i)).length = b.toNat := by
  have small := lt_of_le_of_lt (List.length_filter_le (fun i => fired z (pin i)) rs) bound
  have bit : Memory.bitWord b = Memory.natWord b.toNat := by cases b <;> rfl
  rw [activeLine_eval bits, bit]
  constructor
  · intro h
    have smallBit : b.toNat < Memory.fieldModulus := by cases b <;> decide
    simpa only [Memory.natWord_val small, Memory.natWord_val smallBit] using congrArg Fin.val h
  · exact congrArg Memory.natWord

private def headers (cat : List MemorySpec) (pin : Nat → Pin) (j : Nat) (rs : List Nat) :
    List Equation :=
  [Row.product (.ofConst 1 - .var (112*j) - activeLine pin rs) (.ofConst 1) 0,
   Row.product (activeLine pin (rs.filter fun i => writes (pin i))) (.ofConst 1) (.var (112*j+1)),
   Row.product (activeLine pin (rs.filter fun i => isRam cat (pin i).1)) (.ofConst 1) (.var (112*j+2))]

private def headerSem (cat : List MemorySpec) (pin : Nat → Pin) (rs : List Nat) (z : Values)
    (op : Option PortAccess) : Prop :=
  (rs.filter fun i => fired z (pin i)).length = op.isSome.toNat ∧
  ∀ i ∈ rs, fired z (pin i) = true → ∃ a, op = some a ∧ flags cat (pin i) a

private theorem selected_eq_bit {z : Values} {pin : Nat → Pin} {rs : List Nat}
    (bits : switches z pin rs) (bound : rs.length < Params.v1Modulus) (keep : Nat → Bool)
    (b : Bool) :
    (activeLine pin (rs.filter keep)).eval z = Memory.bitWord b ↔
      ((rs.filter fun i => fired z (pin i)).filter keep).length = b.toNat := by
  have selected : switches z pin (rs.filter keep) := fun i h => bits i (List.mem_filter.mp h).1
  rw [activeLine_eq_bit selected (lt_of_le_of_lt (List.length_filter_le keep rs) bound)]
  simp only [List.filter_filter, Bool.and_comm]

private theorem selected_flags {cat : List MemorySpec} {pin : Nat → Pin} {rs : List Nat}
    {op : Option PortAccess} (count : rs.length = op.isSome.toNat) :
    ((rs.filter fun i => writes (pin i)).length = (Memory.Joint.publicSlot op).isWrite.toNat ∧
     (rs.filter fun i => isRam cat (pin i).1).length = (Memory.Joint.publicSlot op).isRam.toNat) ↔
    ∀ i ∈ rs, ∃ a, op = some a ∧ flags cat (pin i) a := by
  cases op with
  | none =>
    obtain rfl := List.length_eq_zero_iff.mp count
    simp [Memory.Joint.publicSlot, OpSlot.padSlot]
  | some a =>
    obtain ⟨i, rfl⟩ := List.length_eq_one_iff.mp count
    have singleton (p : Nat → Bool) (b : Bool) :
        ([i].filter p).length = b.toNat ↔ b = p i := by
      cases h : p i <;> cases b <;> simp [h]
    rw [singleton, singleton]
    simp [Memory.Joint.publicSlot, flags]

private theorem headers_iff {cat : List MemorySpec} {pin : Nat → Pin} {j : Nat}
    {rs : List Nat} {z : Values} {op : Option PortAccess}
    (encoded : encodes z j op) (bound : rs.length < Params.v1Modulus) (bits : switches z pin rs) :
    RowsHold z (headers cat pin j rs) ↔ headerSem cat pin rs z op := by
  have pad : 1 - Memory.bitWord (Memory.Joint.publicSlot op).pad = Memory.bitWord op.isSome := by
    cases op <;> simp [Memory.Joint.publicSlot, OpSlot.padSlot, Memory.bitWord]
  simp only [headers, rowsHold_cons, rowsHold_nil, and_true, Row.product_holds, Lin.eval_sub,
    Lin.eval_ofConst, Lin.eval_var, Lin.eval_zero, mul_one, sub_eq_zero, encoded.1, encoded.2.1,
    encoded.2.2.1, pad, headerSem]
  rw [eq_comm, activeLine_eq_bit bits bound, selected_eq_bit bits bound, selected_eq_bit bits bound]
  apply and_congr_right
  intro count
  rw [selected_flags count, List.forall_mem_filter]

#print axioms activationRows_iff
#print axioms headers_iff

end JointBridge.Ports
