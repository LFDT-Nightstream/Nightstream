import Batteries.Tactic.OpenPrivate
import scripts.Create.JointSlot
import scripts.Create.JointRustSyntax
import ProtogaLattice.Implementation.Nebula.Circuit.StepDecode
import tests.Meta.AxiomAudit

namespace CreateHistory.JointCircuit.Rust

open private Program Program.guards Program.source Program.target decoded from scripts.Create.JointRustSyntax
open ProtogaLattice.Exec Circuit Memory
open ProtogaLattice.Protocols.Memory
open Fin.CommRing

private def localBits (l : Layout) := (max l.rom l.ram).log2

private theorem localBits_eq (l : Layout) : localBits l = l.geometry.addrWidth := by
  have mono {a b : ℕ} (le : a ≤ b) : a.log2 ≤ b.log2 := by
    by_cases zero : a = 0
    · simp [zero]
    exact (Nat.le_log2 (by omega)).mpr ((Nat.log2_self_le zero).trans le)
  change (max l.rom l.ram).log2 = max l.rom.log2 l.ram.log2
  rcases le_total l.rom l.ram with le | le
  · rw [max_eq_right le,max_eq_right (mono le)]
  · rw [max_eq_left le,max_eq_left (mono le)]

private def packBits (bits : List ℕ) : Linear :=
  ⟨0,bits.mapIdx fun i bit => (bit,natWord (1 <<< i))⟩

private theorem packBits_eq (xs : List ℕ) : packBits xs = Slot.chunk xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [Slot.chunk,← ih]
    change Lin.mk 0 ((x::xs).mapIdx fun i bit => (bit,natWord (1 <<< i))) =
      Lin.mk (0+2*0) ((x,1) :: ((xs.mapIdx fun i bit => (bit,natWord (1 <<< i))).map
        fun t => (t.1,2*t.2)))
    simp only [List.mapIdx_cons,Nat.shiftLeft_eq,one_mul,pow_zero,natWord_one,
      mul_zero,add_zero,List.cons.injEq,true_and,Lin.mk.injEq]
    apply List.ext_getElem (by simp)
    intro i hi hj
    simp only [List.getElem_mapIdx,List.getElem_map,pow_succ',natWord_mul,
      show natWord 2 = 2 by rfl]

private theorem bit_range (start width : ℕ) :
    List.range' start width = List.ofFn (fun i : Fin width => start+i.val) := by
  apply List.ext_getElem (by simp)
  intro i hi hj
  simp [List.getElem_range',List.getElem_ofFn]

private structure SlotBits where
  active : ℕ
  store : ℕ
  isRam : ℕ
  localAddress : List ℕ
  read : List ℕ
  write : List ℕ
  stamp : List ℕ
  gap : List ℕ

private def takeSlot (l : Layout) (start : ℕ) : SlotBits :=
  let addr := start+3
  let read := addr+localBits l
  let write := read+32
  let stamp := write+32
  let gap := stamp+l.stampWidth
  ⟨start,start+1,start+2,List.range' addr (localBits l), List.range' read 32,
    List.range' write 32,List.range' stamp l.stampWidth,List.range' gap l.stampWidth⟩

private def slotInputs (b : SlotBits) :=
  [b.active,b.store,b.isRam] ++ b.localAddress ++ b.read ++ b.write ++ b.stamp ++ b.gap

private def slotWire (l : Layout) (b : SlotBits) (prior : Linear) : JointProgram.Wire → Linear
  | .active => .var b.active
  | .store => .var b.store
  | .isRam => .var b.isRam
  | .localAddress => packBits b.localAddress
  | .read => packBits b.read
  | .write => packBits b.write
  | .stamp => packBits b.stamp
  | .gap => packBits b.gap
  | .prior => prior
  | .romHigh => packBits (b.localAddress.drop l.rom.log2)
  | .ramHigh => packBits (b.localAddress.drop l.ram.log2)

private theorem input_order (l : Layout) (start : ℕ) :
    slotInputs (takeSlot l start) =
      let s := Slot.columns l.geometry start
      s.lane ++ List.ofFn s.gap := by
  simp only [slotInputs,takeSlot,localBits_eq,Slot.columns,Slot.lane,bit_range]
  rfl

private theorem slotWire_eq (l : Layout) (start : ℕ) (prior : Linear) :
    slotWire l (takeSlot l start) prior = (Slot.columns l.geometry start).wires prior := by
  funext i
  cases i <;> simp only [slotWire,takeSlot,Slot.columns,Slot.wires,localBits_eq,
    packBits_eq,bit_range] <;> rfl

private def evaluate (w : JointProgram.Wire → Linear) : JointProgram.Expr → Linear
  | .wire x => w x
  | .one => .ofConst 1
  | .zero => 0
  | .add a b => evaluate w a + evaluate w b
  | .sub a b => evaluate w a - evaluate w b

private theorem evaluate_eq (w : JointProgram.Wire → Linear) (x : JointProgram.Expr) :
    evaluate w x = Slot.lowerExpr w x := by
  induction x <;> simp_all [evaluate,Slot.lowerExpr]

private def slotRows (p : Program) (l : Layout) (start : ℕ) (prior : Linear) : List Gate :=
  let bits := takeSlot l start
  let read := evaluate (slotWire l bits prior)
  (slotInputs bits).map (fun x => Row.product (.var x) (.var x) (.var x)) ++
    (Program.guards p).map fun g => Row.product (read g.a) (read g.b) (read g.c)

private theorem slotRows_eq (l : Layout) (start : ℕ) (prior : Linear) :
    slotRows decoded l start prior = (Slot.columns l.geometry start).rows prior := by
  simp only [slotRows,input_order,slotWire_eq,evaluate_eq]
  rfl

private def slotRecords (p : Program) (l : Layout) (start : ℕ) (prior : Linear) : Linear × Linear :=
  let w := slotWire l (takeSlot l start) prior
  let address := w .localAddress + Lin.smul (natWord l.rom) (w .isRam)
  let stride := (1 <<< 32) <<< l.stampWidth
  let base := Lin.smul (natWord stride) address
  let record (r : JointProgram.Record) :=
    base + Lin.smul (natWord (1 <<< 32)) (evaluate w r.stamp) + evaluate w r.value
  (record (Program.source p),record (Program.target p))

private theorem slotRecords_eq (l : Layout) (start : ℕ) (prior : Linear)
    (romSize : l.rom = l.geometry.romSize) :
    slotRecords decoded l start prior =
      ((Slot.columns l.geometry start).record JointProgram.source,
       (Slot.columns l.geometry start).record JointProgram.target) := by
  simp only [slotRecords,slotWire_eq,romSize,evaluate_eq,Nat.shiftLeft_eq,one_mul,← pow_add]
  rfl

#audit_axioms CreateHistory.JointCircuit.Rust.slotRows_eq private_in scripts.Create.JointRustSlot
#audit_axioms CreateHistory.JointCircuit.Rust.slotRecords_eq private_in scripts.Create.JointRustSlot

end CreateHistory.JointCircuit.Rust
