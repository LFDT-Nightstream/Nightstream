import ProtogaLattice.Proofs.Compression.Batch.Projection

/-! # Little-endian coefficient bits for the outer tags and responses -/

namespace ProtogaLattice.RoK.Batch

open Math Gates Finset
open scoped BigOperators Classical

abbrev WordBits := Fin 64 → Bool
abbrev RingBits := Fin 64 → WordBits
abbrev TagBits := Fin 17 → RingBits

def writeWord (x : Base) : WordBits := fun j => x.val.testBit j.val

noncomputable def readWord (w : WordBits) : Base :=
  ∑ i, if w i then (2 : Base)^i.val else 0

theorem sum_bits (n x : ℕ) (small : x < 2^n) :
    (∑ i : Fin n, if x.testBit i.val then (2:ℕ)^i.val else 0) = x := by
  induction n generalizing x with
  | zero =>
    simp only [pow_zero] at small
    simp [Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ small)]
  | succ n ih =>
    rw [pow_succ] at small
    have rest := (Nat.div_lt_iff_lt_mul (by decide : 0 < 2)).mpr small
    rw [Fin.sum_univ_succ,Fin.val_zero,Nat.testBit_eq_decide_div_mod_eq]
    have tails :
        (∑ i : Fin n, if x.testBit i.succ.val then (2:ℕ)^i.succ.val else 0) = x/2*2 := by
      rw [← ih _ rest,sum_mul]
      apply sum_congr rfl
      intro i _
      simp only [Fin.val_succ,ite_mul,zero_mul,pow_succ,Nat.testBit_div_two]
    rw [tails]
    simp only [pow_zero,Nat.div_one,decide_eq_true_eq]
    split <;> omega

theorem read_write_word (x : Base) : readWord (writeWord x) = x := by
  have h := congrArg (fun n : ℕ => (n:Base))
    (sum_bits 64 x.val ((ZMod.val_lt x).trans_le (by decide : Params.v1Modulus ≤ 2^64)))
  rw [Nat.cast_sum,ZMod.natCast_zmod_val] at h
  refine Eq.trans (sum_congr rfl ?_) h
  intro i _
  by_cases bit : x.val.testBit i.val = true <;> simp [writeWord,bit]

noncomputable def writeRing (r : Ring64) : RingBits := fun i => writeWord (Nega.cf Base 64 r i)

noncomputable def readRing (w : RingBits) : Ring64 :=
  (Nega.cf Base 64).symm fun i => readWord (w i)

theorem read_write_ring (r : Ring64) : readRing (writeRing r) = r := by
  simp only [readRing,writeRing,read_write_word,LinearEquiv.symm_apply_apply]

noncomputable def writeTag (x : Image17) : TagBits := fun i => writeRing (x i)

noncomputable def readTag (w : TagBits) : Image17 := fun i => readRing (w i)

theorem read_write_tag (x : Image17) : readTag (writeTag x) = x := by
  funext i
  exact read_write_ring _

theorem tag_width : Width TagBits (17*4096) := by
  have h := Width.array (ι := Fin 17) (Width.array (ι := Fin 64) (Width.array (ι := Fin 64) Width.bit))
  simpa only [Fintype.card_fin] using h

end ProtogaLattice.RoK.Batch
