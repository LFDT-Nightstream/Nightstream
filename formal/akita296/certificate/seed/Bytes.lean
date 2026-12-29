import Broadcast
import Common
import Parse
namespace Sweep
open Checkpoint ProtogaLattice.Compression.Akita.Replay
open ProtogaLattice.Compression.Akita.AjtaiSetupV1
set_option maxRecDepth 8192
def unlane (p : Fin 256) (x : Wide) : UInt64 :=
  ⟨(BitVec.ofBoolListLE (List.ofFn (n := 64) fun j => x.getLsbD (256*j.val+p.val))).cast List.length_ofFn⟩

theorem unlane_eq {p x y} (h : Rep p x y) : unlane p x = y := by
  apply UInt64.toBitVec_inj.mp
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  unfold unlane
  rw [BitVec.getLsbD_cast, BitVec.getLsbD_ofBoolListLE, List.getD_eq_getElem?_getD,
    List.getElem?_ofFn]
  simpa only [hi, ↓reduceDIte, Option.getD_some] using h i hi

def unstate (p : Fin 256) (s : WState) : Shake128.State :=
  ⟨unlane p s.a00, unlane p s.a10, unlane p s.a20, unlane p s.a30, unlane p s.a40, unlane p s.a01, unlane p s.a11, unlane p s.a21, unlane p s.a31, unlane p s.a41, unlane p s.a02, unlane p s.a12, unlane p s.a22, unlane p s.a32, unlane p s.a42, unlane p s.a03, unlane p s.a13, unlane p s.a23, unlane p s.a33, unlane p s.a43, unlane p s.a04, unlane p s.a14, unlane p s.a24, unlane p s.a34, unlane p s.a44⟩
theorem unstate_eq {p s t} (h : Good p s t) : unstate p s = t := by
  cases t
  unfold unstate
  congr 1
  · exact unlane_eq h.a00
  · exact unlane_eq h.a10
  · exact unlane_eq h.a20
  · exact unlane_eq h.a30
  · exact unlane_eq h.a40
  · exact unlane_eq h.a01
  · exact unlane_eq h.a11
  · exact unlane_eq h.a21
  · exact unlane_eq h.a31
  · exact unlane_eq h.a41
  · exact unlane_eq h.a02
  · exact unlane_eq h.a12
  · exact unlane_eq h.a22
  · exact unlane_eq h.a32
  · exact unlane_eq h.a42
  · exact unlane_eq h.a03
  · exact unlane_eq h.a13
  · exact unlane_eq h.a23
  · exact unlane_eq h.a33
  · exact unlane_eq h.a43
  · exact unlane_eq h.a04
  · exact unlane_eq h.a14
  · exact unlane_eq h.a24
  · exact unlane_eq h.a34
  · exact unlane_eq h.a44

def slice (states : Nat → Lanes) (size : Nat) : ByteArray :=
  ⟨Array.ofFn fun i : Fin size => Keccak.getByte (states (i.val/136)) (i.val%136)⟩

theorem slice_succ (states : Nat → Lanes) (size : Nat) :
    slice states (size+1) = (slice states size).push
      (Keccak.getByte (states (size/136)) (size%136)) := by
  apply ByteArray.ext
  exact Array.ofFn_succ

def blockAt (emitted : Nat) := (emitted-1)/136

theorem emitted (states : Nat → Lanes) (total : Nat)
    (next : ∀ i, i+1 ≤ blockAt total → Keccak.permute (states i) = states (i+1)) :
    emit 0 total (states 0, ByteArray.empty) = (states (blockAt total),slice states total) := by
  induction total with
  | zero => rfl
  | succ n ih =>
    have bound : blockAt n ≤ blockAt (n+1) := by unfold blockAt; omega
    rw [emit_add 0 n 1, ih (fun i hi => next i (by omega))]
    change step _ (0+n) = _
    simp only [Nat.zero_add, step, blockAt, Nat.add_sub_cancel, slice_succ]
    by_cases h : n ≠ 0 ∧ n%136=0
    · have eq : (n-1)/136+1=n/136 := by omega
      rw [ite_eq_left h]
      rw [next _ (by unfold blockAt; omega),eq]
    · have eq : (n-1)/136=n/136 := by omega
      simp only [h, ↓reduceIte, eq]

def iterState (start : Shake128.State) : Nat → Shake128.State
  | 0 => start
  | n+1 => Shake128.permute (iterState start n)

def bytesOfPacked (p : Fin 256) (blocks : Nat → WState) (n : Nat) : ByteArray :=
  slice (fun j => Keccak.ofState (unstate p (blocks j))) n

theorem packedHash (p : Fin 256) (seed : ByteArray) (blocks : Nat → WState) (bytes : Nat)
    (start : Shake128.State) (init : absorb (Setup.pageHeader seed p.val) = Keccak.ofState start)
    (verified : ∀ j ≤ blockAt bytes, Good p (blocks j) (iterState start j)) :
    Setup.shake256 (Setup.pageHeader seed p.val) bytes = bytesOfPacked p blocks bytes := by
  let states := fun i => Keccak.ofState (unstate p (blocks i))
  have state_eq (i : Nat) (hi : i ≤ blockAt bytes) : states i = Keccak.ofState (iterState start i) :=
    congrArg Keccak.ofState (unstate_eq (verified i hi))
  have head := state_eq 0 (Nat.zero_le _)
  rw [hash_emit, init, show Keccak.ofState start = states 0 from head.symm]
  rw [emitted states bytes]
  · rfl
  · intro i hi
    rw [state_eq i (by omega), state_eq _ hi]
    rfl

theorem pageFromPacked (p : Fin 256) (seed : ByteArray) (blocks : Nat → WState) (n : Nat)
    (words : Array Fq) (start : Shake128.State)
    (init : absorb (Setup.pageHeader seed p.val) = Keccak.ofState start)
    (verified : ∀ j ≤ blockAt (8*(n+64)), Good p (blocks j) (iterState start j))
    (count : words.size = n+64) (canonical : SeedPage.Valid (bytesOfPacked p blocks (8*(n+64))) words) :
    Setup.page seed p.val n = some (words.extract 0 n) :=
  SeedPage.pageOfBytes (packedHash p seed blocks _ start init verified) count canonical
#print axioms pageFromPacked
end Sweep
