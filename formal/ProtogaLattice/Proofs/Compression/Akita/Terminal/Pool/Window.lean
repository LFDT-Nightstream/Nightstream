import ProtogaLattice.Proofs.Compression.Akita.Terminal.Nonce.Support
import ProtogaLattice.Proofs.Transcript.Duplex.PermutationWalk

/-!
# Keccak rate bytes consumed by the terminal pool after the work nonces
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPoolWindow

open AkitaFoldResponse RoK.PermutationWalk

theorem blocks_walk (n : ℕ) (s : Array UInt64) :
    (blocks n s).1 = (walk Keccak.keccakF s n).flatMap (Keccak.rateBytes 136) := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih => simp only [blocks,walk,List.flatMap_cons,← ih]

theorem physical_window (start : AkitaOrdinaryChild.Cursor) (r w : ℕ) :
    let input := ((start.word r.toUInt64).word w.toUInt64).state
    let rates := (walk Keccak.keccakF input 38).flatMap (Keccak.rateBytes 136)
    let stream : Stream := ⟨AkitaRecursiveFold.afterWork start r w,8⟩
    (stream.take 5112).1 = (rates.drop 8).take 5112 ∧ (stream.take 5112).2.offset.val = 88 := by
  let input := ((start.word r.toUInt64).word w.toUInt64).state
  let s := Keccak.keccakF input
  let a := Keccak.rateBytes 136 s
  let b := (blocks 37 s).1
  have size : a.length = 136 := by simp [a,Keccak.rateBytes]
  dsimp only
  rw [show 38 = 37+1 by decide,walk,List.flatMap_cons]
  unfold AkitaRecursiveFold.afterWork
  unfold Stream.take
  simp only [show (8 : Fin 137).val = 8 by decide, show 136-8=128 by decide,
    show ¬ 5112 ≤ 128 by decide, dite_false, show 5112-128=4984 by decide,
    show (4984-1)/136+1=37 by decide]
  change a.drop 8 ++ b.take 4984 = (((a ++ (walk Keccak.keccakF s 37).flatMap (Keccak.rateBytes 136)).drop 8).take 5112) ∧ _
  constructor
  · rw [← blocks_walk,List.drop_append,List.take_append]
    simp [size,List.length_drop,b]
  · trivial

theorem work_byte (s : Array UInt64) :
    AkitaRingSwitch.workPasses 3 s = decide (((Keccak.rateBytes 136 s)[0]'(by simp [Keccak.rateBytes])).toNat % 8 = 0) := by
  simp only [AkitaRingSwitch.workPasses,Keccak.rateBytes,List.getElem_map,List.getElem_range]
  simp [UInt64.toNat_toUInt8,Nat.mod_mod_of_dvd]
  exact Bool.eq_iff_iff.mpr (by simp)

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPoolWindow
