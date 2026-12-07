import PackedView
import DigitEnd
open NightstreamFPrime.Spec.Compression.Akita NightstreamFPrime.Spec.Compression.Akita.Replay
namespace LaneMath
open PackedView

def units (d : Nat) := Kron.pack (fun _ => 1) d
def maskNat (d k : Nat) := units d * (2^k-1)
theorem mask_eq (d k : Nat) : maskNat d k = mask d k := by
  simp only [maskNat, units, mask, Kron.pack_eq, Finset.sum_mul, Nat.one_mul]
  exact Finset.sum_congr rfl fun i _ => Nat.mul_comm _ _
theorem units_digit {i d : Nat} (hi : i < d) : Kron.digit (units d) i = 1 := by
  rw [units,Kron.digit_pack _ _ (by intro; decide), ite_eq_left hi]

structure Bounded (d n x : Nat) : Prop where
  fits : x < Kron.base ^ d
  small : ∀ i < d, Kron.digit x i < n

theorem bounded {d k x : Nat} (hk : k ≤ 95) (fit : x < Kron.base ^ d)
    (bits : x &&& maskNat d k = x) : Bounded d (2^k) x := by
  rw [mask_eq] at bits
  have le : 2^k ≤ 2^95 := Nat.pow_le_pow_right (by decide) hk
  exact ⟨fit,fun i _ => smallDigit bits (by unfold Kron.base; omega) i⟩

theorem linear {d i x y n m : Nat} (hx : Bounded d n x) (hy : Bounded d m y)
    (a b : Nat) (safe : a*(n-1)+b*(m-1)<Kron.base) (idx : i<d) :
    Kron.digit (a*x+b*y) i = a*Kron.digit x i+b*Kron.digit y i := by
  have expr : a*x+b*y = Kron.pack (fun j => a*Kron.digit x j+b*Kron.digit y j) d := by
    have xx : Kron.pack (Kron.digit x) d = x := (packDigits x d).trans (Nat.mod_eq_of_lt hx.fits)
    have yy : Kron.pack (Kron.digit y) d = y := (packDigits y d).trans (Nat.mod_eq_of_lt hy.fits)
    calc
      a*x+b*y = a*Kron.pack (Kron.digit x) d+b*Kron.pack (Kron.digit y) d := by rw [xx, yy]
      _ = _ := by simp only [Kron.pack_eq,Nat.add_mul,Finset.sum_add_distrib,Finset.mul_sum,Nat.mul_assoc]
  rw [expr, Kron.digit_pack _ _ ?_,ite_eq_left idx]
  intro j
  by_cases hj : j<d
  · exact lt_of_le_of_lt (Nat.add_le_add (Nat.mul_le_mul_left _ (by have := hx.small j hj; omega))
      (Nat.mul_le_mul_left _ (by have := hy.small j hj; omega))) safe
  · have hx0 : Kron.digit x j=0 := by
      unfold Kron.digit
      rw [Nat.div_eq_of_lt (lt_of_lt_of_le hx.fits (Nat.pow_le_pow_right (by decide) (by omega)))]
      rfl
    have hy0 : Kron.digit y j=0 := by
      unfold Kron.digit
      rw [Nat.div_eq_of_lt (lt_of_lt_of_le hy.fits (Nat.pow_le_pow_right (by decide) (by omega)))]
      rfl
    simp [hx0,hy0,Kron.base]

end LaneMath
namespace LaneMath
theorem packLt {d : Nat} {f : Nat → Nat} (bound : ∀ i, f i < Kron.base) : Kron.pack f d < Kron.base^d := by
  induction d generalizing f with
  | zero => exact Nat.zero_lt_one
  | succ d ih =>
    have h := ih (f := fun i => f (i+1)) (fun i => bound (i+1))
    have lt := bound 0
    rw [Kron.pack,pow_succ']
    exact lt_of_lt_of_le (Nat.add_lt_add_right lt _) (by simpa [Nat.mul_add,Nat.add_comm] using Nat.mul_le_mul_left Kron.base h)

theorem unitsB (d : Nat) : Bounded d 2 (units d) := by
  refine ⟨packLt (f := fun _ => 1) (fun _ => by decide), fun i hi => ?_⟩
  rw [units_digit hi]; decide

def plane (x d r k : Nat) := (x >>> r) &&& maskNat d k

theorem plane_digit {d i x r k : Nat} (idx : i<d) (lim : r+k ≤ 96) :
    Kron.digit (plane x d r k) i = Kron.digit x i / 2^r % 2^k := by
  rw [plane,mask_eq,Nat.shiftRight_eq_div_pow,PackedView.digit_and,PackedView.mask,
    Kron.digit_pack _ _ (fun _ => ?_),ite_eq_left idx,Nat.and_two_pow_sub_one_eq_mod]
  unfold Kron.digit
  simp only [Nat.div_div_eq_div_mul, Nat.mul_comm (2^r)]
  let t := x / Kron.base^i
  have e : Kron.base = 2^r * 2^(96-r) := by rw [Kron.base, ← pow_add]; congr 1; omega
  rw [← Nat.div_div_eq_div_mul]
  change (t / 2^r % Kron.base) % 2^k = (t%Kron.base) / 2^r % 2^k
  have dv : 2^k ∣ Kron.base := Nat.pow_dvd_pow _ (by omega : k≤96)
  rw [Nat.mod_mod_of_dvd _ dv]
  nth_rw 1 [e]
  rw [Nat.mod_mul_right_div_self,Nat.mod_mod_of_dvd]
  exact Nat.pow_dvd_pow _ (by omega)
  have h : 2^k ≤ Kron.base := Nat.pow_le_pow_right (by decide) (by omega)
  have := Nat.two_pow_pos k
  omega

end LaneMath
