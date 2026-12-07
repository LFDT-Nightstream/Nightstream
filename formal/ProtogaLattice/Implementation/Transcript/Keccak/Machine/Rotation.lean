import ProtogaLattice.Implementation.Transcript.Keccak.Machine.Chi

/-!
# Rotating a Keccak lane with eight byte registers (FIPS 202 Algorithms 1–2)
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeccakMachine
open ByteProgram

theorem rotl_bits (w : UInt64) (r : Fin 64) :
    (Keccak.rotl w r.val.toUInt64).toBitVec = w.toBitVec.rotateLeft r.val := by
  by_cases h : r.val = 0
  · simp [Keccak.rotl,h,BitVec.rotateLeft_def,BitVec.ushiftRight_eq_zero (le_refl 64)]
  have sub : (64 : UInt64) - r.val.toUInt64 = (64 - r.val).toUInt64 :=
    (UInt64.ofNat_sub (show r.val ≤ 64 by omega)).symm
  have sub64 : 64 - r.val < 64 := by omega
  have sub64' : 64 - r.val < 18446744073709551616 := by omega
  have lt64' : r.val < 18446744073709551616 := by omega
  simp [Keccak.rotl,sub,BitVec.rotateLeft_def,BitVec.ushiftRight_eq',BitVec.shiftLeft_eq',
    Nat.mod_eq_of_lt r.isLt,Nat.mod_eq_of_lt sub64,Nat.mod_eq_of_lt sub64',
    Nat.mod_eq_of_lt lt64']

theorem lane_bit (w : UInt64) (k b : Fin 8) :
    (laneByte w k).toBitVec.getLsbD b.val = w.toBitVec.getLsbD (8*k.val+b.val) := by
  simp [laneByte,BitVec.ushiftRight_eq',b.isLt,Nat.mod_eq_of_lt (show 8*k.val < 64 by omega),
    Nat.mod_eq_of_lt (show 8*k.val < 18446744073709551616 by omega)]

def previousByte (k : Fin 8) (r : Fin 64) (extra : ℕ) : Fin 8 :=
  ⟨(k.val + 16 - r.val / 8 - extra)%8,by omega⟩

def rotatedByte {n : ℕ} (w : Fin 8 → Expr n) (r : Fin 64) (k : Fin 8) : Expr n :=
  let bits := r.val % 8
  if bits = 0 then w (previousByte k r 0)
  else .binary (fun a b => (a <<< bits.toUInt8) ||| (b >>> (8-bits).toUInt8))
    (w (previousByte k r 0)) (w (previousByte k r 1))

theorem rotl_bit (w : UInt64) (r : Fin 64) (k b : Fin 8) :
    (laneByte (Keccak.rotl w r.val.toUInt64) k).toBitVec.getLsbD b.val =
      w.toBitVec.getLsbD ((8*k.val+b.val+64-r.val)%64) := by
  rw [lane_bit,rotl_bits,BitVec.getLsbD_rotateLeft_of_le r.isLt]
  split
  · congr 1; omega
  · simp only [show 8*k.val+b.val < 64 by omega,decide_true,Bool.true_and]
    congr 1; omega

theorem rotatedByte_correct {n : ℕ} (regs : Fin n → UInt8) (w : Fin 8 → Expr n) (v : UInt64)
    (hw : ∀ k, eval regs (w k) = laneByte v k) (r : Fin 64) (k : Fin 8) :
    eval regs (rotatedByte w r k) = laneByte (Keccak.rotl v r.val.toUInt64) k := by
  rw [← UInt8.toBitVec_inj,BitVec.eq_of_getLsbD_eq_iff]
  intro b hb
  rw [rotl_bit v r k ⟨b,hb⟩]
  simp only [rotatedByte]
  split
  next h =>
    rw [hw,lane_bit _ _ ⟨b,hb⟩]
    congr 1; dsimp only [previousByte]; omega
  next h =>
    have lo : r.val%8 < 256 := by omega
    have hi : 8-r.val%8 < 256 := by omega
    have hi8 : 8-r.val%8 < 8 := by omega
    have bits : ∀ i : Fin 8, ∀ j, j < 8 → (laneByte v i).toBitVec.getLsbD j =
      v.toBitVec.getLsbD (8*i.val+j) := fun i j h => lane_bit v i ⟨j,h⟩
    simp only [eval,hw,UInt8.toBitVec_or,UInt8.toBitVec_shiftLeft,UInt8.toBitVec_shiftRight,
      BitVec.ushiftRight_eq',BitVec.shiftLeft_eq',BitVec.getLsbD_or,BitVec.getLsbD_shiftLeft,
      BitVec.getLsbD_ushiftRight]
    simp [hb,Nat.mod_eq_of_lt lo,Nat.mod_eq_of_lt hi,Nat.mod_eq_of_lt hi8]
    by_cases hb' : b < r.val%8
    · simp [hb',bits _ _ (show 8 - r.val%8 + b < 8 by omega)]
      congr 1; dsimp only [previousByte]; omega
    · have no : (laneByte v (previousByte k r 1)).toBitVec.getLsbD (8 - r.val%8+b) = false :=
        BitVec.getLsbD_of_ge _ _ (by omega)
      simp [hb',no,bits _ _ (show b-r.val%8 < 8 by omega)]
      congr 1; dsimp only [previousByte]; omega

end ProtogaLattice.Exec.IVC.LaneCost.KeccakMachine
