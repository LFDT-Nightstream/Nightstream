import Bytes
namespace Sweep
open ProtogaLattice.Compression.Akita.Replay
open ProtogaLattice.Compression.Akita.AjtaiSetupV1
open Checkpoint
theorem sliceByte (states : Nat → Lanes) (i n : Nat) (hi : i<n) :
    (slice states n).get! i = Keccak.getByte (states (i/136)) (i%136) := by
  change (Array.ofFn (n:=n) _)[i]! = _
  simp [hi]

def part (x : UInt64) (j : Nat) : UInt8 := (x >>> (8*j).toUInt64).toUInt8

theorem slicePart (states : Nat → Lanes) (i j n : Nat) (hj : j<8) (hi : 8*i+j < n) :
    (slice states n).get! (8*i+j) = part ((states (i/17))[i%17]!) j := by
  rw [sliceByte _ _ _ hi]
  unfold Keccak.getByte part
  rw [show (8*i+j)/136=i/17 by omega, show ((8*i+j)%136)/8=i%17 by omega,
    show (8*i+j)%136%8=j by omega]

theorem combineParts (x : UInt64) :
    (List.range 8).foldr (fun j (acc : UInt64) => (acc <<< 8) ||| (part x j).toUInt64) 0 = x := by
  change (((((((((((((((((0 : UInt64) <<< 8) ||| (part x 7).toUInt64) <<< 8) ||| (part x 6).toUInt64) <<< 8) ||| (part x 5).toUInt64) <<< 8) ||| (part x 4).toUInt64) <<< 8) ||| (part x 3).toUInt64) <<< 8) ||| (part x 2).toUInt64) <<< 8) ||| (part x 1).toUInt64) <<< 8) ||| (part x 0).toUInt64) = x
  unfold part
  rw [show (8*0 : Nat).toUInt64 = (0 : UInt64) by decide]
  rw [show (8*1 : Nat).toUInt64 = (8 : UInt64) by decide]
  rw [show (8*2 : Nat).toUInt64 = (16 : UInt64) by decide]
  rw [show (8*3 : Nat).toUInt64 = (24 : UInt64) by decide]
  rw [show (8*4 : Nat).toUInt64 = (32 : UInt64) by decide]
  rw [show (8*5 : Nat).toUInt64 = (40 : UInt64) by decide]
  rw [show (8*6 : Nat).toUInt64 = (48 : UInt64) by decide]
  rw [show (8*7 : Nat).toUInt64 = (56 : UInt64) by decide]
  apply UInt64.toBitVec_inj.mp
  change (((((((((((((((((0 : BitVec 64) <<< (8:Nat)) ||| (((x.toBitVec >>> (56:Nat)).setWidth 8).setWidth 64)) <<< (8:Nat)) ||| (((x.toBitVec >>> (48:Nat)).setWidth 8).setWidth 64)) <<< (8:Nat)) ||| (((x.toBitVec >>> (40:Nat)).setWidth 8).setWidth 64)) <<< (8:Nat)) ||| (((x.toBitVec >>> (32:Nat)).setWidth 8).setWidth 64)) <<< (8:Nat)) ||| (((x.toBitVec >>> (24:Nat)).setWidth 8).setWidth 64)) <<< (8:Nat)) ||| (((x.toBitVec >>> (16:Nat)).setWidth 8).setWidth 64)) <<< (8:Nat)) ||| (((x.toBitVec >>> (8:Nat)).setWidth 8).setWidth 64)) <<< (8:Nat)) ||| (((x.toBitVec >>> (0:Nat)).setWidth 8).setWidth 64)) = x.toBitVec
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  interval_cases i <;> simp

private theorem foldSame {β : Type} (f g : Nat → β → β) (b : β) : ∀ l : List Nat,
    (∀ i ∈ l, ∀ acc, f i acc = g i acc) → l.foldr f b = l.foldr g b
  | [], _ => rfl
  | i :: l, same => by
    simp only [List.foldr_cons]
    rw [foldSame f g b l fun j mem => same j (List.mem_cons_of_mem _ mem), same i List.mem_cons_self]

theorem sliceWord (states : Nat → Lanes) (i n : Nat) (hi : 8*(i+1) ≤ n) :
    Setup.word (slice states n) (8*i) = (states (i/17))[i%17]! := by
  rw [← combineParts ((states (i/17))[i%17]!)]
  unfold Setup.word
  apply foldSame
  intro j hj acc
  have bound := List.mem_range.mp hj
  rw [slicePart states i j n bound (by omega)]

def rateWord (start : Shake128.State) (j i : Nat) : UInt64 :=
  (Keccak.ofState (iterState start j))[i]!

def pageWords (start : Shake128.State) (n : Nat) : Array Fq :=
  Array.ofFn fun i : Fin n => ⟨rateWord start (i.val/17) (i.val%17)⟩

theorem pageCanonical (p : Fin 256) (seed : ByteArray) (blocks : Nat → WState)
    (start : Shake128.State) (init : absorb (Setup.pageHeader seed p.val) = Keccak.ofState start)
    (verified : ∀ j < 245, Good p (blocks j) (iterState start j))
    (canonical : ∀ j < 245, ∀ i < 17, Fq.ofWord? (rateWord start j i) = some ⟨rateWord start j i⟩) :
    Setup.page seed p.val 4096 = some ((pageWords start 4160).extract 0 4096) := by
  have bits : blockAt (8*(4096+64)) = 244 := by decide
  apply pageFromPacked p seed blocks 4096 (pageWords start 4160) start init (fun j hj => verified j (by omega))
  · simp [pageWords]
  · constructor
    · simp only [bytesOfPacked, slice, ByteArray.size, pageWords, Array.size_ofFn]
    · intro ⟨i,hi⟩
      have small : i < 4160 := by simpa [pageWords] using hi
      change Fq.ofWord? (Setup.word (slice (fun j => Keccak.ofState (unstate p (blocks j))) _) (8*i)) = _
      rw [sliceWord _ _ _ (by omega), unstate_eq (verified (i/17) (by omega))]
      simpa only [pageWords,Array.getElem_ofFn,rateWord] using canonical (i/17) (by omega) (i%17) (by omega)
def packedWords (p : Fin 256) (blocks : Nat → WState) : Array Fq :=
  Array.ofFn fun i : Fin 4096 => ⟨(Keccak.ofState (unstate p (blocks (i.val/17))))[i.val%17]!⟩

theorem packedPageCanonical (p : Fin 256) (seed : ByteArray) (blocks : Nat → WState)
    (start : Shake128.State) (init : absorb (Setup.pageHeader seed p.val) = Keccak.ofState start)
    (verified : ∀ j < 245, Good p (blocks j) (iterState start j))
    (canonical : ∀ j < 245, ∀ i < 17, Fq.ofWord? (rateWord start j i) = some ⟨rateWord start j i⟩) :
    Setup.page seed p.val 4096 = some (packedWords p blocks) := by
  rw [pageCanonical p seed blocks start init verified canonical]
  apply congrArg some
  apply Array.ext
  · simp [pageWords,packedWords]
  · intro i h₁ h₂
    have hi : i<4096 := by simpa [packedWords] using h₂
    simp only [pageWords,packedWords,Array.getElem_extract,Array.getElem_ofFn,Nat.zero_add]
    rw [unstate_eq (verified (i/17) (by omega))]
    rfl

#print axioms pageCanonical
#print axioms packedPageCanonical
end Sweep
