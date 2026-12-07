import ProtogaLattice.Spec.Parameters.Ring
import Mathlib.Algebra.CharP.Frobenius
import Mathlib.Algebra.CharP.Algebra
import ProtogaLattice.Foundations.Ring.Rq.Ring

/-!
# Inverting the terminal Akita challenge in the v1 negacyclic ring

DR-022 fixes the ring. The Frobenius with exponent q³² fixes the coefficient field and
the residue of X because q³² is one modulo 128. Cancelling a unit gives its inverse.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPower

open Math Polynomial Params

theorem nega_frobenius_fixed {p n k : ℕ} [Fact p.Prime] [NeZero n]
    (h : p^k % (2*n) = 1) (x : Nega (ZMod p) n) : x^(p^k) = x := by
  let R := Nega (ZMod p) n
  let _ : Nontrivial R := (Nega.cf (ZMod p) n).toEquiv.nontrivial
  let _ : CharP R p := charP_of_injective_ringHom (algebraMap (ZMod p) R).injective p
  have period : (Nega.θ (ZMod p) n)^(2*n) = 1 := by
    rw [Nat.mul_comm,pow_mul,Nega.θ_pow_self,neg_one_sq]
  have root : (Nega.θ (ZMod p) n)^(p^k) = Nega.θ (ZMod p) n := by
    calc
      _ = (Nega.θ (ZMod p) n)^((2*n)*((p^k)/(2*n)) + (p^k)%(2*n)) :=
        congrArg _ (Nat.div_add_mod ..).symm
      _ = _ := by rw [pow_add,pow_mul,period,one_pow,one_mul,h,pow_one]
  have fixed : iterateFrobenius R p k = RingHom.id R :=
    AdjoinRoot.ringHom_ext (Subsingleton.elim ..) root
  exact DFunLike.congr_fun fixed x

theorem nega64_frobenius_fixed (x : NegaQ v1Modulus 64) : x^(v1Modulus^32) = x :=
  nega_frobenius_fixed (by decide) x

theorem inverse_power_of_fixed {M : Type*} [Monoid M] (x : M) (unit : IsUnit x)
    {m : ℕ} (large : 2 ≤ m) (fixed : x^m = x) : x * x^(m-2) = 1 := by
  apply unit.mul_left_cancel
  rw [← pow_succ',← pow_succ',mul_one,show m-2+1+1=m by omega]
  exact fixed

theorem nega64_inverse_power (x : NegaQ v1Modulus 64) (unit : IsUnit x) :
    x * x^(v1Modulus^32 - 2) = 1 :=
  inverse_power_of_fixed x unit (by decide) (nega64_frobenius_fixed x)

abbrev Ring := RqC v1Modulus 64

def powBits : Nat → Nat → Ring → Ring → Ring
  | 0, _, _, out => out
  | bits + 1, n, base, out =>
    if n = 0 then out
    else powBits bits (n / 2) (base * base) (if n % 2 = 1 then out * base else out)

def challengeInverse (c : Ring) : Ring :=
  powBits 2048 (Params.v1Modulus ^ 32 - 2) c 1

theorem powBits_correct (bits n : Nat) (base out : Ring) (fits : n < 2^bits) :
    RqC.toRq (powBits bits n base out) = RqC.toRq out * (RqC.toRq base)^n := by
  induction bits generalizing n base out with
  | zero =>
    have h : n = 0 := by simpa using fits
    rw [h,powBits,pow_zero,mul_one]
  | succ k ih =>
    rw [powBits]
    split
    next h => rw [h,pow_zero,mul_one]
    next =>
      have smaller : n/2 < 2^k := by rw [pow_succ] at fits; omega
      rw [ih _ _ _ smaller,RqC.toRq_mul,← sq,← pow_mul]
      split
      next h =>
        rw [RqC.toRq_mul,mul_assoc,← pow_succ',show 2*(n/2)+1=n by omega]
      next h => rw [show 2*(n/2)=n by omega]

set_option exponentiation.threshold 2048 in
theorem challengeInverse_correct (x : Ring) (unit : IsUnit (RqC.toRq x)) :
    x * challengeInverse x = 1 := by
  have fit : Params.v1Modulus^32 - 2 < 2^2048 := by
    have h := Nat.pow_lt_pow_left (by decide : Params.v1Modulus < 2^64) (by decide : 32 ≠ 0)
    rw [← pow_mul] at h
    exact lt_of_le_of_lt (Nat.sub_le ..) h
  apply RqC.toRq_injective
  rw [RqC.toRq_mul,challengeInverse,powBits_correct _ _ _ _ fit,RqC.toRq_one,one_mul]
  exact nega64_inverse_power _ unit

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPower
