import ProtogaLattice.Implementation.Nebula.Circuit.JointOperations

/-!
# Application inputs and memory columns

DR-038. The program reads the same ports as the memory circuit. The local stamps
and gaps are private to the memory checks. The ROM bits serve both boundaries.
-/

namespace ProtogaLattice.Exec.Memory.Joint

open ProtogaLattice.Protocols.Memory Unified
open Fin.CommRing

variable {p : Geometry} {a : AppShape}

structure Program extends AppShape where
  inputWidth : ℕ
  rows : List Expr

def publicSlot : Option PortAccess → OpSlot
  | none => OpSlot.padSlot
  | some op => ⟨false, op.isWrite, op.isRam, op.addr, op.vr, op.vw, 0⟩

def appView (p : Geometry) (a : AppShape) (s t : Fin a.width → F)
    (u : Fin a.aux → F) (ports : List (Option PortAccess)) : AppView p a :=
  ⟨s,t,u,fun j => encodeOp p (publicSlot (ports.getD j.val none)) 0⟩

def Program.step (prog : Program) (p : Geometry) :
    Transition (Fin prog.width → F) := fun s ports t =>
  ports.length = p.bOps ∧ ∃ u, ConstraintsHold
    (appView p prog.toAppShape s t u ports).env prog.rows

structure Inputs (p : Geometry) (a : AppShape) where
  app : AppView p a
  prior : Fin p.bOps → F
  initial : Fin p.cells → Fin 32 → F
  finalRam : Fin p.ramSize → Fin 32 → F
  stamp : Fin p.cells → Fin p.wTs → F
  programRoot : Fin 4 → F

namespace Inputs

variable (x : Inputs p a)

def accesses : List (Access p) := List.ofFn fun j => (x.app.ops j,x.prior j)

def finalValue (i : Fin p.cells) : Fin 32 → F :=
  if h : i.val < p.romSize then x.initial i else x.finalRam ⟨i.val - p.romSize, by
    have : i.val < p.romSize + p.ramSize := i.isLt
    omega⟩

def before : Machine :=
  ⟨fun i => if h : i < p.cells then ⟨bitsNat (x.initial ⟨i,h⟩),0⟩ else ⟨0,0⟩,0⟩

def after : Machine :=
  ⟨fun i => if h : i < p.cells then
    ⟨bitsNat (x.finalValue ⟨i,h⟩),bitsNat (x.stamp ⟨i,h⟩)⟩ else ⟨0,0⟩,0⟩

def decode : Step (Fin a.width → F) :=
  ⟨x.before, x.after, x.app.appIn, x.app.appOut, slots x.accesses⟩

theorem slots_eq : slots x.accesses = List.ofFn fun j => (x.app.ops j).decode := by
  rw [slots, accesses, List.map_ofFn]
  rfl

theorem ports_eq : x.decode.ports = List.ofFn fun j => (x.app.ops j).decode.port := by
  rw [Step.ports, decode, slots_eq, List.map_ofFn]
  rfl

theorem image_before : image p x.before = fun i => bitsNat (x.initial i) := by
  funext i
  simp [image,before]

theorem image_after : image p x.after = fun i => bitsNat (x.finalValue i) := by
  funext i
  simp [image,after]

theorem after_fits : x.after.memory.Fits p := by
  intro i h
  simp only [after,dite_eq_left h]
  exact ⟨bitsNat_lt _,bitsNat_lt _⟩

end Inputs

namespace Layout

variable (p : Geometry) (a : AppShape)

def countBase := AppView.count p a
def beforeBase := countBase p a + p.bOps
def ramBase := beforeBase p a + p.cells * 32
def stampBase := ramBase p a + p.ramSize * 32
def rootBase := stampBase p a + p.cells * p.wTs
def switchBase := rootBase p a + 4

def op (j : Fin p.bOps) : SlotForm p :=
  let col := fun k => Expr.var (AppView.slotStart a + j * Words.opWords p + k)
  ⟨col Words.opPad, col Words.opIsWrite, col Words.opIsRam,
    fun k => col (Words.opAddr k), fun k => col (Words.opVr p k), fun k => col (Words.opVw p k),
    fun k => col (Words.opRt p k),fun k => col (Words.opDiff p k)⟩

def operations : List (AccessForm p) :=
  List.ofFn fun j => (op p a j, Expr.var (countBase p a + j.val))

def initial (i : Fin p.cells) (k : Fin 32) : Expr := .var (beforeBase p a + i * 32 + k.val)
def finalRam (i : Fin p.ramSize) (k : Fin 32) : Expr := .var (ramBase p a + i * 32 + k.val)
def stamp (i : Fin p.cells) (k : Fin p.wTs) : Expr := .var (stampBase p a + i * p.wTs + k.val)
def finalValue (i : Fin p.cells) : Fin 32 → Expr :=
  if h : i.val < p.romSize then initial p a i else finalRam p a ⟨i.val - p.romSize, by
    have : i.val < p.romSize + p.ramSize := i.isLt
    omega⟩

def values (v : Env) : Inputs p a where
  app := ⟨fun i => v i, fun i => v (a.width + i.val), fun i => v (2 * a.width + i.val),
    fun j => (op p a j).values v⟩
  prior j := v (countBase p a + j)
  initial i k := (initial p a i k).eval v
  finalRam i k := (finalRam p a i k).eval v
  stamp i k := (stamp p a i k).eval v
  programRoot i := v (rootBase p a + i)

theorem operations_values (v : Env) :
    (operations p a).map (accessValues v) = (values p a v).accesses := by
  rw [operations,List.map_ofFn]
  rfl

theorem finalValue_values (v : Env) (i : Fin p.cells) :
    (fun k => (finalValue p a i k).eval v) = (values p a v).finalValue i := by
  unfold finalValue Inputs.finalValue
  split <;> rfl

def appWire (k : ℕ) : Expr :=
  if k < AppView.slotStart a then .var k
  else match slotAt (AppView.slotStart a) (Words.opWords p) p.bOps k with
    | some (_,i) => if i < 3 + p.addrWidth + 64 then .var k else 0
    | none => 0

theorem op_word (v : Env) (j : Fin p.bOps) {k : ℕ} (h : k < Words.opWords p) :
    ((op p a j).values v).word k = v (AppView.slotStart a + j * Words.opWords p + k) := by
  let u := fun x => v (AppView.slotStart a + (x-112))
  have same : (op p a j).values v = OpSlotBits.ofWords p u j := by
    simp only [SlotForm.values, op, Function.comp_def, Expr.eval, OpSlotBits.ofWords, u, Words.op]
    simp [Nat.add_assoc]
  rw [same, OpSlotBits.word_ofWords _ _ h]
  simp [u, Words.op, Nat.add_assoc]

theorem public_word {s : OpSlotBits p} (wf : s.WellFormed) (i : ℕ) :
    (encodeOp p (publicSlot s.decode.port) 0).word i =
      if i < 3 + p.addrWidth + 64 then s.word i else 0 := by
  obtain ⟨pad,w,r,addr,vr,vw,_⟩ := lane_bits wf.bits
  have clear : s.decode.pad = true → s.decode = OpSlot.padSlot := by
    intro h
    have zero := wf.padTail (StepWitness.toBool_true.mp h)
    simp only [OpSlotBits.lane,List.cons_append,List.tail_cons,List.mem_append,
      List.mem_cons,List.mem_ofFn] at zero
    have address : ∀ k, s.addr k = 0 := fun k => zero _ (by simp)
    have read : ∀ k, s.vr k = 0 := fun k => zero _ (by simp)
    have write : ∀ k, s.vw k = 0 := fun k => zero _ (by simp)
    have stamp : ∀ k, s.rt k = 0 := fun k => zero _ (by simp)
    change toBool s.pad = true at h
    simp [OpSlotBits.decode,h,zero s.isRam (by simp),zero s.isWrite (by simp),
      StepWitness.toBool_zero,StepWitness.bitsNat_zero address,StepWitness.bitsNat_zero read,
      StepWitness.bitsNat_zero write,StepWitness.bitsNat_zero stamp, OpSlot.padSlot]
  have pub : publicSlot s.decode.port = { s.decode with rt := 0 } := by
    cases h : s.decode.pad with
    | false => simp [OpSlot.port,h,publicSlot]
    | true => rw [clear h]; rfl
  rw [pub]
  simp only [OpSlotBits.word, encodeOp, OpSlotBits.decode, bitWord_toBool pad,
    bitWord_toBool w, bitWord_toBool r, canonical_bits addr, canonical_bits vr, canonical_bits vw]
  have zeros (k : Fin p.wTs) : natBits p.wTs 0 k = 0 := by simp [natBits,bitWord]
  split_ifs <;> first | rfl | exact zeros _ | omega

theorem appWire_value (v : Env) (wf : ∀ j, ((values p a v).app.ops j).WellFormed) :
    (fun k => (appWire p a k).eval v) =
      (appView p a (values p a v).app.appIn (values p a v).app.appOut
        (values p a v).app.aux (values p a v).decode.ports).env := by
  funext k
  rw [Inputs.ports_eq]
  unfold appWire appView AppView.env
  by_cases lo : k < a.width
  · rw [ite_eq_left (show k < AppView.slotStart a by unfold AppView.slotStart; omega),dite_eq_left lo]
    rfl
  rw [dite_eq_right lo]
  by_cases mid : k < 2 * a.width
  · rw [ite_eq_left (show k < AppView.slotStart a by unfold AppView.slotStart; omega),dite_eq_left mid]
    change v k = v (a.width + (k-a.width))
    congr 1; omega
  rw [dite_eq_right mid]
  by_cases hi : k < AppView.slotStart a
  · rw [ite_eq_left hi,dite_eq_left hi]
    change v k = v (2*a.width + (k-2*a.width))
    congr 1; omega
  rw [ite_eq_right hi,dite_eq_right hi]
  rcases h : slotAt (AppView.slotStart a) (Words.opWords p) p.bOps k with _ | ⟨j,i⟩
  · rfl
  · obtain ⟨bound,off⟩ := slotAt_offset Words.opWords_pos h
    simp only [List.getD_eq_getElem _ _ (show j.val < (List.ofFn fun j =>
      ((values p a v).app.ops j).decode.port).length by simp),List.getElem_ofFn, Fin.eta, public_word p (wf j) i]
    split
    · exact (congrArg v off).trans (op_word p a v j bound).symm
    · rfl

end Layout
end ProtogaLattice.Exec.Memory.Joint
