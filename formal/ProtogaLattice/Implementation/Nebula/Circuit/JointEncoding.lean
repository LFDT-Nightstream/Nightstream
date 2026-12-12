import ProtogaLattice.Implementation.Nebula.Circuit.JointImage
import ProtogaLattice.Implementation.Nebula.Circuit.JointDigest

/-!
# From a joint memory step to circuit inputs

DR-038. Sequential execution preserves the ROM. The input columns therefore suffice
to open both endpoints of the step with the same program digest.
-/

namespace ProtogaLattice.Exec.Memory.Joint

open ProtogaLattice.Protocols.Memory Unified
open Fin.CommRing

local notation "K" => ZMod fieldModulus

variable {p : Geometry} {a : AppShape} {prog : Program}

theorem rom_unchanged {l : List PortAccess} {m n : Machine} (run : accessAll p m l = some n)
    {i : ℕ} (rom : i < p.romSize) : (n.memory i).value = (m.memory i).value := by
  induction l generalizing m with
  | nil =>
    rw [accessAll_nil, Option.some.injEq] at run
    rw [run]
  | cons op rest ih =>
    change (access p m op).bind (fun mid => accessAll p mid rest) = some n at run
    obtain ⟨mid,first,tail⟩ := Option.bind_eq_some_iff.mp run
    rw [ih tail]
    unfold access at first
    split at first
    · next h =>
      cases first
      by_cases addr : i = op.globalIndex p
      · subst i
        have bank : op.isRam = false := by
          cases e : op.isRam
          · rfl
          · simp [PortAccess.globalIndex,e] at rom
        have read : op.isWrite = false := by
          cases e : op.isWrite
          · rfl
          · exact Bool.noConfusion (bank.symm.trans (h.1.2.2.2.2 e))
        simp only [Machine.apply,Function.update_self]
        exact (h.1.2.2.2.1 read).trans h.2.symm
      · simp [Machine.apply,Function.update_of_ne addr]
    · contradiction

def romDigest (p : Geometry) (m : Machine) :=
  digest 0x50474c52414d02 (((List.ofFn (image p m)).take p.romSize).map natWord)

def Inputs.Opens (x : Inputs p a) : Prop :=
  ∀ k : Fin 4, (romDigest p x.before).getD k.val 0 = x.programRoot k

theorem cells_congr {x y : Mem} (h : ∀ i < p.cells, x i = y i) :
    cells p x = cells p y := by
  apply List.map_congr_left
  intro i hi
  rw [h i (List.mem_range.mp hi)]

structure Encodes (x : Inputs p a) (w : Step (Fin a.width → F)) : Prop where
  input : x.app.appIn = w.input
  output : x.app.appOut = w.output
  ops : x.decode.slots = w.slots
  initial : image p x.before = image p w.before
  final : ∀ i < p.cells, x.after.memory i = w.after.memory i

theorem Encodes.last {x : Inputs p a} {w : Step (Fin a.width → F)} (h : Encodes x w) :
    image p x.after = image p w.after := by
  funext i
  exact congrArg Cell.value (h.final i i.isLt)

theorem Encodes.ports {x : Inputs p a} {w : Step (Fin a.width → F)} (h : Encodes x w) :
    x.decode.ports = w.ports := by rw [Step.ports, h.ops]; rfl

theorem Encodes.route {x : Inputs p a} {w : Step (Fin a.width → F)} (h : Encodes x w)
    (r : Network (source K p w.before w.slots) (target K p w.after w.slots)) :
    RoutedInputs x := by
  have first : cells p (reset x.before).memory = cells p (reset w.before).memory := by
    apply cells_congr
    intro i hi
    exact congrArg (fun v => Protocols.Memory.Cell.mk v 0) (congrFun h.initial ⟨i,hi⟩)
  unfold RoutedInputs source target
  rw [h.ops,first,cells_congr h.final]
  exact r

def inputsFor (w : Step (Fin a.width → F)) (xs : Fin p.bOps → Access p) (u : Fin a.aux → F) :
    Inputs p a where
  app := ⟨w.input,w.output,u,fun j => (xs j).1⟩
  prior j := (xs j).2
  initial i := natBits 32 (w.before.memory i).value
  finalRam j := natBits 32 (w.after.memory (p.romSize+j)).value
  stamp i := natBits p.wTs (w.after.memory i).stamp
  programRoot k := (romDigest p w.before).getD k.val 0

theorem inputsFor_bits (w : Step (Fin a.width → F)) (xs : Fin p.bOps → Access p) (u : Fin a.aux → F) :
    (inputsFor (a := a) w xs u).Bits :=
  ⟨fun _ _ => bitWord_isBit _,fun _ _ => bitWord_isBit _,fun _ _ => bitWord_isBit _⟩

theorem inputsFor_encodes {w : Step (Fin a.width → F)} {xs : Fin p.bOps → Access p} {u : Fin a.aux → F}
    (ops : slots (List.ofFn xs) = w.slots)
    (first : ∀ i < p.cells, (w.before.memory i).value < 2^32)
    (last : w.after.memory.Fits p)
    (rom : ∀ i < p.romSize, (w.after.memory i).value = (w.before.memory i).value) :
    Encodes (inputsFor (a := a) w xs u) w := by
  refine ⟨rfl,rfl,ops,?_,?_⟩
  · rw [Inputs.image_before]
    exact funext fun i => bitsNat_natBits (first i i.isLt)
  · intro i hi
    simp only [Inputs.after,dite_eq_left hi]
    have finalValue : bitsNat ((inputsFor (a := a) w xs u).finalValue ⟨i,hi⟩) =
        (w.after.memory i).value := by
      unfold Inputs.finalValue
      split
      · next h =>
        rw [rom i h]
        exact bitsNat_natBits (first i hi)
      · next h =>
        change ¬ i < p.romSize at h
        change bitsNat (natBits 32 (w.after.memory (p.romSize+(i-p.romSize))).value) = _
        rw [Nat.add_sub_of_le (by omega : p.romSize ≤ i)]
        exact bitsNat_natBits (last i hi).1
    rw [finalValue]
    change Protocols.Memory.Cell.mk _ (bitsNat (natBits p.wTs (w.after.memory i).stamp)) = _
    rw [bitsNat_natBits (last i hi).2]

theorem encode_step {w : Step (Fin prog.width → F)} (bounds : GeometryBounds p)
    (fits : p.FitsWord fieldModulus) (h : Holds K p (prog.step p) w) :
    ∃ x : Inputs p prog.toAppShape, Encodes x w ∧ Valid prog x ∧ RoutedInputs x ∧ x.Opens := by
  obtain ⟨n,accesses,lastImage⟩ := step_sound fits h (real := w.before) rfl
  obtain ⟨width,⟨_,u,app⟩,first,last,ops,net⟩ := (holds_iff_rows bounds).mp h
  obtain ⟨l,eq,valid⟩ := encode_slots ops
  have len : l.length = p.bOps := by rw [← width,← eq,slots,List.length_map]
  let xs : Fin p.bOps → Access p := fun i => l.get ⟨i.val,by rw [len]; exact i.isLt⟩
  have list : List.ofFn xs = l := by
    apply List.ext_getElem (by simp [len])
    intro i _ _
    simp [xs]
  have rom : ∀ i < p.romSize, (w.after.memory i).value = (w.before.memory i).value := by
    intro i hi
    have below : i < p.cells := hi.trans_le (Nat.le_add_right _ _)
    exact (congrFun lastImage ⟨i,below⟩).symm.trans (rom_unchanged accesses hi)
  let x := inputsFor (a := prog.toAppShape) w xs u
  have e : Encodes x w := inputsFor_encodes (by rw [list,eq]) first last rom
  refine ⟨x,e,⟨inputsFor_bits _ _ _,?_,?_⟩,e.route net,?_⟩
  · change Checked p 0 (List.ofFn xs)
    rwa [list]
  · rw [e.ports,e.input,e.output]
    exact app
  · intro k
    rw [romDigest,e.initial]
    rfl

end ProtogaLattice.Exec.Memory.Joint
