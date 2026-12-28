import tests.Whiteout.NativeVector

/-! # Signed rotation windows in the native create layout -/

namespace Whiteout.StepSpin

open Whiteout.Native Whiteout.FiatShamir ProtogaLattice.Math Finset
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

private abbrev Z := Fin 1410304 → ℤ
private abbrev C := Fin 64 → ℤ

private def dot (x y : Z) : ℤ := ∑ a, x a * y a

private def window (s : Z) (b : Fin 5509) (i : Fin 512) : ℤ :=
  if h : i.val < 256 then -s ⟨b.val * 256 + i.val, by omega⟩
  else s ⟨b.val * 256 + (i.val - 256), by omega⟩

private def rot (s : Z) (j : Fin 64) : Z :=
  fun a => window s ⟨a.val / 256, by omega⟩ ⟨256 - j.val * 4 + a.val % 256, by omega⟩

private def source (j : Fin 64) (a : Fin 1410304) : Fin 1410304 :=
  ⟨a.val / 256 * 256 + (256 - j.val * 4 + a.val % 256) % 256, by omega⟩

private theorem rot_apply (s : Z) (j : Fin 64) (a : Fin 1410304) :
    rot s j a = if a.val % 256 < j.val * 4 then -s (source j a) else s (source j a) := by
  simp only [rot, window, source]
  split_ifs
  · apply congrArg Neg.neg
    apply congrArg s
    exact Fin.ext (by dsimp only; omega)
  · omega
  · omega
  · apply congrArg s
    exact Fin.ext (by dsimp only; omega)

private theorem rot_zero (s : Z) : rot s 0 = s := by
  funext a
  rw [rot_apply, ite_eq_right (by simp)]
  apply congrArg s
  apply Fin.ext
  simp only [source, Fin.val_zero]
  omega

private theorem rot_bound {s : Z} (hs : ∀ a, |s a| ≤ 127) (j : Fin 64) (a : Fin 1410304) :
    |rot s j a| ≤ 127 := by
  rw [rot_apply]
  split <;> simpa only [abs_neg] using hs (source j a)

private theorem rot_i8 {s : Z} (hs : ∀ a, |s a| ≤ 127) (j : Fin 64) (a : Fin 1410304) :
    rot s j a = (if a.val % 256 < j.val * 4 then -Int8.ofInt (s (source j a))
      else Int8.ofInt (s (source j a))).toInt := by
  have h := abs_le.mp (hs (source j a))
  have byte := Int8.toInt_ofInt_of_le (n := s (source j a)) (by omega) (by omega)
  rw [rot_apply]
  split
  · rw [Int8.toInt_neg, byte, Int.bmod_eq_of_le (by omega) (by omega)]
  · exact byte.symm

private theorem source_bijective (j : Fin 64) : Function.Bijective (source j) := by
  apply Finite.injective_iff_bijective.mp
  intro a b h
  simp only [source, Fin.mk.injEq] at h
  apply Fin.ext
  omega

private theorem source_difference (i j : Fin 64) (h : i ≤ j) (a : Fin 1410304) :
    source ⟨j.val - i.val, by omega⟩ (source i a) = source j a := by
  apply Fin.ext
  simp only [source]
  omega

private theorem dot_rot (s : Z) (i j : Fin 64) (h : i ≤ j) :
    dot (rot s i) (rot s j) = dot s (rot s ⟨j.val - i.val, by omega⟩) := by
  refine Fintype.sum_equiv (Equiv.ofBijective (source i) (source_bijective i)) _ _ ?_
  intro a
  change rot s i a * rot s j a = s (source i a) * rot s ⟨j.val - i.val, _⟩ (source i a)
  rw [rot_apply, rot_apply, rot_apply, source_difference i j h]
  delta source
  dsimp only
  split <;> split
  · rw [ite_eq_right (by omega), neg_mul_neg]
  · omega
  · rw [ite_eq_left (by omega)]
  · rw [ite_eq_right (by omega)]

private theorem source_reflect (j : Fin 64) (h : 0 < j.val) (a : Fin 1410304) :
    source ⟨64 - j.val, by omega⟩ (source j a) = a := by
  apply Fin.ext
  simp only [source]
  omega

private theorem dot_reflect (s : Z) (j : Fin 64) (h : 0 < j.val) :
    dot s (rot s ⟨64 - j.val, by omega⟩) = -dot s (rot s j) := by
  unfold dot
  rw [← neg_inj, neg_neg, ← sum_neg_distrib]
  symm
  refine Fintype.sum_equiv (Equiv.ofBijective (source j) (source_bijective j)) _ _ ?_
  intro a
  change s a * rot s j a = -(s (source j a) * rot s ⟨64 - j.val, _⟩ (source j a))
  rw [rot_apply, rot_apply, source_reflect j h]
  delta source
  dsimp only
  split
  · rw [ite_eq_right (by omega), mul_neg, mul_comm]
  · rw [ite_eq_left (by omega), mul_neg, neg_neg, mul_comm]

private theorem dot_half (s : Z) : dot s (rot s 32) = 0 := by
  have h : dot s (rot s 32) = -dot s (rot s 32) := dot_reflect s 32 (by decide)
  omega

private def lift (c : C) : ChallengeRing :=
  (Nega.cf (ZMod Q) 64).symm fun j => (c j : ZMod Q)

private theorem lift_add (a b : C) : lift (a + b) = lift a + lift b := by
  apply (Nega.cf (ZMod Q) 64).injective
  funext j
  simp only [lift, map_add, Pi.add_apply, LinearEquiv.apply_symm_apply, Int.cast_add]

private def cell (i : Fin slices) (t : Fin 64) : Fin 1410304 :=
  ⟨physical i t, by
    have hi : i.val < 22036 := i.isLt
    delta physical Cut.position
    omega⟩

private def pack (z : Z) : Vec slices := fun i => lift fun t => z (cell i t)

private theorem pack_response {z : Z} {digits : ℕ → ℤ}
    (h : ∀ a : Fin 1410304, digits a.val = z a) : pack z = responseVector digits := by
  funext i
  delta pack lift responseVector
  apply congrArg (Nega.cf (ZMod Q) 64).symm
  funext t
  exact congrArg (fun n : ℤ => (n : ZMod Q)) (h (cell i t)).symm

private theorem rot_contribution (s : Z) (j : Fin 64) (i : Fin slices) (t : Fin 64) :
    rot s j (cell i t) = ∑ k : Fin 64, s (cell i k) * negaSign 64 j k t := by
  let k : Fin 64 := ⟨(64 - j.val + t.val) % 64, by omega⟩
  rw [rot_apply, sum_eq_single k]
  · have move : source j (cell i t) = cell i k := by
      apply Fin.ext
      simp only [source, cell, physical, Cut.position, k]
      omega
    have lane : (cell i t).val % 256 = t.val * 4 + i.val % 4 := by
      simp only [cell, physical, Cut.position]
      omega
    have hk : k.val = (64 - j.val + t.val) % 64 := rfl
    rw [move, lane, negaSign]
    split_ifs <;> omega
  · intro l _ ne
    have hk : k.val = (64 - j.val + t.val) % 64 := rfl
    rw [negaSign, ite_eq_right (by omega), ite_eq_right (by omega), mul_zero]
  · simp

private theorem pack_shift (z s : Z) (c : C) :
    pack (fun a => z a + ∑ j, c j * rot s j a) = pack z + lift c • pack s := by
  funext i
  apply (Nega.cf (ZMod Q) 64).injective
  funext t
  simp only [pack, lift, Pi.add_apply, Pi.smul_apply, smul_eq_mul, map_add,
    Nega.cf_mul_eq_sum_negaSign, LinearEquiv.apply_symm_apply, Int.cast_add,
    Int.cast_sum, Int.cast_mul, rot_contribution, mul_sum, mul_assoc]

end
end Whiteout.StepSpin
