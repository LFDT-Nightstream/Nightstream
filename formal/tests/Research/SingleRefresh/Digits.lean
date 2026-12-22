import ProtogaLattice.Spec.Parameters.Ring
import ProtogaLattice.Foundations.Norms.BasisDigits
import ProtogaLattice.Proofs.Folding.SlackFold.Extract

/-! # Balanced ternary splitting and witness bounds for a 64-fold interval -/

set_option maxRecDepth 6000

namespace ProtogaLattice.Research.SingleRefresh
open ProtogaLattice.Math ProtogaLattice.Params ProtogaLattice.Protocols Finset
noncomputable section

abbrev R := NegaQ v1Modulus 64
abbrev N := negaNorm v1Modulus 64
abbrev Coins := Fin 10 → R
abbrev Vec (m : ℕ) := Fin m → R
variable {m : ℕ}

def trit (x : ℤ) : ℤ := (x + 1) % 3 - 1
def quotient (x : ℤ) : ℤ := (x + 1) / 3

theorem digit_step (x : ℤ) :
    x = trit x + 3 * quotient x ∧ -1 ≤ trit x ∧ trit x ≤ 1 := by
  unfold trit quotient
  omega

def remainder : ℕ → ℤ → ℤ
  | 0, x => x
  | n+1, x => remainder n (quotient x)

def recomposed : ℕ → ℤ → ℤ
  | 0, _ => 0
  | n+1, x => trit x + 3 * recomposed n (quotient x)

theorem exact_digits (n : ℕ) (x : ℤ) (h : 2 * |x| < 3 ^ n) :
    remainder n x = 0 ∧ recomposed n x = x := by
  induction n generalizing x with
  | zero =>
    simp only [pow_zero, Int.abs_eq_natAbs] at h
    have : x = 0 := by omega
    simp [remainder, recomposed, this]
  | succ n ih =>
    rw [pow_succ] at h
    obtain ⟨k, hk⟩ : Odd ((3 : ℤ) ^ n) := (show Odd (3 : ℤ) from ⟨1, by decide⟩).pow
    obtain ⟨hz, he⟩ := ih (quotient x) (by unfold quotient; simp only [Int.abs_eq_natAbs] at h ⊢; omega)
    rw [remainder, recomposed, hz, he]
    exact ⟨rfl, (digit_step x).1.symm⟩

theorem ten_trits (x : ℤ) (hx : |x| ≤ 29524) :
    remainder 10 x = 0 ∧ recomposed 10 x = x :=
  exact_digits 10 x (by norm_num; omega)

def radix (i : Fin 10) : R := 3 ^ i.val

def mix (c : Coins) (d : Fin 10 → Vec m) : Vec m := ∑ i, c i • d i

structure Split (w : Vec m) (d : Fin 10 → Vec m) : Prop where
  recompose : mix radix d = w
  small : ∀ i, N.vecNorm (d i) ≤ 1

def Short (c : Coins) : Prop := ∀ i, c i ∈ nega64ChallengeSet.C

theorem splittable (w : Vec m) (hw : N.vecNorm w ≤ 29524) : ∃ d, Split w d := by
  obtain ⟨d, hd, hn⟩ := exists_vec_balancedDigits_basis
    (b := Nega.basis (ZMod v1Modulus) 64) (Bs := 3) (Bd := 1) (s := 10)
    (by decide) (by decide) hw (by decide)
  exact ⟨d, by simpa only [mix, radix, Nat.cast_ofNat] using hd, hn⟩

theorem short_seed {w : Vec m} {d : Fin 10 → Vec m} {c : Coins}
    (hd : Split w d) (hc : Short c) : N.vecNorm (mix c d) ≤ 1280 := by
  refine (vecNorm_sum_le univ _).trans ?_
  calc
    _ ≤ ∑ _ : Fin 10, 128 := Finset.sum_le_sum fun i _ =>
      (N.vecNorm_smul_le _ _).trans ((Nat.mul_le_mul
        (nega64ChallengeSet.opNorm_le _ (hc i)) (hd.small i)).trans (by rw [nega64ChallengeSet_T]))
    _ = 1280 := by simp

theorem light_bound (seed : Vec m) (h : N.vecNorm seed ≤ 1280)
    {k : ℕ} (hk : k ≤ 64) (z : Fin k → Vec m) (c : Fin k → R)
    (hz : ∀ i, N.vecNorm (z i) ≤ 1) (hc : ∀ i, c i ∈ nega64ChallengeSet.C) :
    N.vecNorm (seed + ∑ i, c i • z i) ≤ 9472 := by
  refine (vecNorm_add_le ..).trans ((Nat.add_le_add h (vecNorm_sum_le _ _)).trans ?_)
  have bound : (∑ i, N.vecNorm (c i • z i)) ≤ ∑ _ : Fin k, 128 :=
    Finset.sum_le_sum fun i _ =>
      (N.vecNorm_smul_le _ _).trans ((Nat.mul_le_mul
        (nega64ChallengeSet.opNorm_le _ (hc i)) (hz i)).trans (by rw [nega64ChallengeSet_T]))
  simp only [sum_const, card_univ, Fintype.card_fin, smul_eq_mul] at bound
  omega

end
end ProtogaLattice.Research.SingleRefresh
