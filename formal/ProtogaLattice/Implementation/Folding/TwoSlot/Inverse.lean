import ProtogaLattice.Spec.Folding.TwoSlot.Schedule
import ProtogaLattice.Proofs.Folding.DigitReset.Rebase
import ProtogaLattice.Foundations.Ring.Rq.Ajtai

/-! # Executable inversion of nonzero v1 challenges -/

namespace ProtogaLattice.Exec.TwoSlot
open ProtogaLattice.Protocols.TwoSlot
open ProtogaLattice.Exec ProtogaLattice.Params ProtogaLattice.Math

abbrev Word := RqC v1Modulus 64
abbrev R := NegaQ v1Modulus 64

def binaryPower : ℕ → Word → ℕ → Word
  | 0, _, _ => 1
  | bits + 1, x, n =>
    let y := binaryPower bits (x * x) (n / 2)
    if n % 2 = 0 then y else x * y

theorem binaryPower_eq (bits : ℕ) (x : Word) (n : ℕ) (fits : n < 2^bits) :
    binaryPower bits x n = x ^ n := by
  induction bits generalizing x n with
  | zero =>
    have : n = 0 := by simpa using fits
    simp [binaryPower, this]
  | succ bits ih =>
    rw [pow_succ] at fits
    rw [binaryPower, ih _ _ (by omega), ← pow_two, ← pow_mul]
    split
    · exact congrArg (x ^ ·) (by omega)
    · rw [← pow_succ']
      exact congrArg (x ^ ·) (by omega)

theorem frobenius_cycle (x : R) : x ^ (v1Modulus ^ 32) = x := by
  let : Nontrivial R := (Nega.cf (ZMod v1Modulus) 64).surjective.nontrivial
  let : CharP R v1Modulus :=
    CharP.of_ringHom_of_ne_zero (algebraMap (ZMod v1Modulus) R) _ (by decide)
  have root : (Nega.θ (ZMod v1Modulus) 64) ^ (v1Modulus ^ 32) = Nega.θ (ZMod v1Modulus) 64 := by
    have h : Nega.θ (ZMod v1Modulus) 64 ^ 128 = 1 := by
      rw [show 128 = 64 * 2 by decide, pow_mul, Nega.θ_pow_self, neg_one_sq]
    rw [pow_eq_pow_mod _ h, show v1Modulus ^ 32 % 128 = 1 by decide, pow_one]
  rw [← iterateFrobenius_def]
  induction x using AdjoinRoot.induction_on with
  | ih p =>
    induction p using Polynomial.induction_on' with
    | add a b ha hb => rw [map_add, map_add, ha, hb]
    | monomial n a =>
      rw [← Polynomial.C_mul_X_pow_eq_monomial, map_mul, map_pow,
        AdjoinRoot.mk_C, AdjoinRoot.mk_X, map_mul, map_pow, iterateFrobenius_def,
        ← map_pow, ZMod.pow_card_pow, iterateFrobenius_def, root]

def reciprocal (c : Word) : Word :=
  if c = 1 then 1 else binaryPower 2048 c (v1Modulus^32 - 2)

set_option maxRecDepth 6000 in
set_option exponentiation.threshold 2048 in
theorem reciprocal_mul (c : Word) (short : c.isChallenge = true) (nz : c ≠ 0) :
    reciprocal c * c = 1 := by
  have zero : (0 : Word) ∈ v1ChallengeSet.C := by
    rw [mem_v1ChallengeSet, RqC.isChallenge_iff]
    intro i
    simp [RqC.zcoeff_zero]
  have unit := v1ChallengeSet.isUnit_sub c ((mem_v1ChallengeSet c).mpr short) 0 zero nz
  rw [sub_zero] at unit
  unfold reciprocal
  split
  · rename_i h
    rw [h, mul_one]
  · rw [binaryPower_eq _ _ _ (by decide)]
    apply unit.mul_right_cancel
    rw [one_mul, ← pow_succ, ← pow_succ,
      show v1Modulus ^ 32 - 2 + 1 + 1 = v1Modulus ^ 32 by decide]
    apply RqC.toRq_injective
    rw [RqC.toRq_npow, frobenius_cycle]

end ProtogaLattice.Exec.TwoSlot
